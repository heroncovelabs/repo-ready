"""RFC 6902 JSON Patch subset: ``add``, ``remove``, ``replace`` and ``test``.

:func:`apply_patch` applies a list of operations to a JSON document and
returns a new document.  The input document is never modified.  The
operations run against a deep copy, so when any operation fails the
:class:`JsonPatchError` propagates and no partial result escapes: the caller
keeps the original document unchanged (atomic rollback).

Paths are JSON Pointers (RFC 6901): ``""`` refers to the whole document and
other paths start with ``/``.  Reference tokens use ``~1`` for ``/`` and
``~0`` for ``~``; any other ``~`` sequence is rejected.  Array indexes must be
canonical decimal integers (no sign, no leading zeros).  The token ``-`` used
with ``add`` appends to an array.

Only the Python standard library is used; results are fully deterministic.

Public API
----------
``PatchOperation``
    Frozen dataclass with ``op``, ``path`` and ``value``.  ``value`` is
    ``None`` for ``remove`` and an actual JSON ``null`` value is carried
    as ``None`` too, so use :func:`parse_patch` for validation.
``parse_patch(patch)``
    Validate a JSON Patch (a list of member dicts) into a tuple of
    :class:`PatchOperation`.
``apply_patch(document, patch)``
    Validate and apply ``patch`` to ``document``; return the patched copy.
``JsonPatchError``
    Raised for malformed patches and for failed operations.  Subclasses
    ``ValueError``.
"""

import copy
import math
from dataclasses import dataclass
from typing import Any

__all__ = ["JsonPatchError", "PatchOperation", "apply_patch", "parse_patch"]

SUPPORTED_OPS = ("add", "remove", "replace", "test")
_VALUE_OPS = frozenset({"add", "replace", "test"})
_MAX_DEPTH = 256


class JsonPatchError(ValueError):
    """Raised for malformed patches, invalid JSON values or failed operations."""


@dataclass(frozen=True)
class PatchOperation:
    """One validated JSON Patch operation.

    Attributes:
        op: One of ``"add"``, ``"remove"``, ``"replace"`` or ``"test"``.
        path: JSON Pointer string (``""`` addresses the whole document).
        value: The operation value for ``add``, ``replace`` and ``test``;
            ``None`` for ``remove``.
    """

    op: str
    path: str
    value: Any = None


def _check_json_value(value: Any, where: str, depth: int = 0) -> None:
    """Raise :class:`JsonPatchError` unless ``value`` is a finite JSON value."""
    if depth > _MAX_DEPTH:
        raise JsonPatchError(f"{where}: nesting deeper than {_MAX_DEPTH}")
    if value is None or isinstance(value, (bool, str, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JsonPatchError(f"{where}: non-finite number {value!r}")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _check_json_value(item, f"{where}/{index}", depth + 1)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise JsonPatchError(f"{where}: object key must be a string, got {key!r}")
            _check_json_value(item, f"{where}/{key}", depth + 1)
        return
    raise JsonPatchError(f"{where}: unsupported JSON value of type {type(value).__name__}")


def _validate_pointer(path: str) -> None:
    """Raise :class:`JsonPatchError` unless ``path`` is a valid JSON Pointer."""
    if path == "":
        return
    if not path.startswith("/"):
        raise JsonPatchError(f"path must be empty or start with '/': {path!r}")
    for token in path[1:].split("/"):
        index = 0
        while index < len(token):
            if token[index] == "~":
                if index + 1 >= len(token) or token[index + 1] not in "01":
                    raise JsonPatchError(f"invalid escape in path {path!r}")
                index += 2
            else:
                index += 1


def parse_patch(patch: Any) -> tuple[PatchOperation, ...]:
    """Validate ``patch`` and return its operations as a tuple.

    Raises:
        JsonPatchError: if ``patch`` is not a list, is empty, or any member is
            not a dict; if ``op`` is missing or unsupported (``move``,
            ``copy`` and other RFC 6902 operations are not implemented); if
            ``path`` is not a valid JSON Pointer; if ``value`` is missing for
            ``add``/``replace``/``test`` or present for ``remove``; if a
            member other than ``op``, ``path`` or ``value`` appears; or if a
            value is not a finite JSON value.
    """
    if not isinstance(patch, list):
        raise JsonPatchError(f"patch must be a list, got {type(patch).__name__}")
    if not patch:
        raise JsonPatchError("patch must contain at least one operation")

    operations = []
    for position, member in enumerate(patch):
        where = f"operation {position}"
        if not isinstance(member, dict):
            raise JsonPatchError(f"{where} must be an object, got {type(member).__name__}")
        unknown = set(member) - {"op", "path", "value"}
        if unknown:
            raise JsonPatchError(f"{where} has unsupported members: {sorted(unknown)}")
        op = member.get("op")
        if not isinstance(op, str) or op not in SUPPORTED_OPS:
            raise JsonPatchError(f"{where} has unsupported op {op!r}")
        path = member.get("path")
        if not isinstance(path, str):
            raise JsonPatchError(f"{where} path must be a string")
        _validate_pointer(path)
        if op in _VALUE_OPS:
            if "value" not in member:
                raise JsonPatchError(f"{where} ({op}) requires a value")
            _check_json_value(member["value"], f"{where} value")
            value = copy.deepcopy(member["value"])
        else:
            if "value" in member:
                raise JsonPatchError(f"{where} (remove) must not have a value")
            value = None
        operations.append(PatchOperation(op=op, path=path, value=value))
    return tuple(operations)


_INDEX_RE_CHARS = frozenset("0123456789")


def _tokens(path: str) -> list[str]:
    """Split a validated JSON Pointer into its unescaped reference tokens."""
    if path == "":
        return []
    return [token.replace("~1", "/").replace("~0", "~") for token in path[1:].split("/")]


def _array_index(token: str, where: str) -> int:
    """Parse a canonical array index token (no sign, no leading zeros)."""
    if not token or any(char not in _INDEX_RE_CHARS for char in token):
        raise JsonPatchError(f"{where}: invalid array index {token!r}")
    if token != "0" and token[0] == "0":
        raise JsonPatchError(f"{where}: array index has a leading zero {token!r}")
    return int(token)


def _json_equal(left: Any, right: Any) -> bool:
    """Compare two JSON values; ``true`` never equals ``1`` and ``1`` equals ``1.0``."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_json_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        if set(left) != set(right):
            return False
        return all(_json_equal(left[key], right[key]) for key in left)
    if type(left) is not type(right):
        return False
    return left == right


def _parent_and_key(document: Any, tokens: list[str], path: str) -> tuple[Any, str]:
    """Walk to the container holding the last token; raise if it is missing."""
    node = document
    for depth, token in enumerate(tokens[:-1]):
        where = f"{path!r} at token {depth}"
        if isinstance(node, dict):
            if token not in node:
                raise JsonPatchError(f"{where}: no member {token!r}")
            node = node[token]
        elif isinstance(node, list):
            index = _array_index(token, where)
            if index >= len(node):
                raise JsonPatchError(f"{where}: index {index} out of range")
            node = node[index]
        else:
            raise JsonPatchError(f"{where}: cannot descend into a scalar")
    if not isinstance(node, (dict, list)):
        raise JsonPatchError(f"{path!r}: parent is a scalar")
    return node, tokens[-1]


def _get(document: Any, tokens: list[str], path: str) -> Any:
    """Return the value addressed by ``tokens``; raise if it does not exist."""
    node = document
    for token in tokens:
        if isinstance(node, dict) and token in node:
            node = node[token]
        elif isinstance(node, list):
            index = _array_index(token, repr(path))
            if index >= len(node):
                raise JsonPatchError(f"{path!r}: index {index} out of range")
            node = node[index]
        else:
            raise JsonPatchError(f"{path!r}: target does not exist")
    return node


def _apply_add(document: Any, tokens: list[str], value: Any, path: str) -> Any:
    if not tokens:
        return copy.deepcopy(value)
    parent, key = _parent_and_key(document, tokens, path)
    if isinstance(parent, dict):
        parent[key] = copy.deepcopy(value)
    elif key == "-":
        parent.append(copy.deepcopy(value))
    else:
        index = _array_index(key, repr(path))
        if index > len(parent):
            raise JsonPatchError(f"{path!r}: index {index} out of range for add")
        parent.insert(index, copy.deepcopy(value))
    return document


def _apply_remove(document: Any, tokens: list[str], path: str) -> Any:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent, key = _parent_and_key(document, tokens, path)
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"{path!r}: no member to remove")
        del parent[key]
    else:
        if key == "-":
            raise JsonPatchError(f"{path!r}: '-' is not a valid index for remove")
        index = _array_index(key, repr(path))
        if index >= len(parent):
            raise JsonPatchError(f"{path!r}: index {index} out of range for remove")
        del parent[index]
    return document


def _apply_replace(document: Any, tokens: list[str], value: Any, path: str) -> Any:
    if not tokens:
        return copy.deepcopy(value)
    parent, key = _parent_and_key(document, tokens, path)
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"{path!r}: no member to replace")
        parent[key] = copy.deepcopy(value)
    else:
        if key == "-":
            raise JsonPatchError(f"{path!r}: '-' is not a valid index for replace")
        index = _array_index(key, repr(path))
        if index >= len(parent):
            raise JsonPatchError(f"{path!r}: index {index} out of range for replace")
        parent[index] = copy.deepcopy(value)
    return document


def _apply_test(document: Any, tokens: list[str], value: Any, path: str) -> Any:
    actual = _get(document, tokens, path)
    if not _json_equal(actual, value):
        raise JsonPatchError(f"{path!r}: test failed, value differs")
    return document


def _apply_one(document: Any, operation: PatchOperation, position: int) -> Any:
    """Apply one validated operation to ``document`` and return the new root."""
    tokens = _tokens(operation.path)
    try:
        if operation.op == "add":
            return _apply_add(document, tokens, operation.value, operation.path)
        if operation.op == "remove":
            return _apply_remove(document, tokens, operation.path)
        if operation.op == "replace":
            return _apply_replace(document, tokens, operation.value, operation.path)
        return _apply_test(document, tokens, operation.value, operation.path)
    except JsonPatchError as exc:
        raise JsonPatchError(f"operation {position} ({operation.op}) failed: {exc}") from None


def apply_patch(document: Any, patch: Any) -> Any:
    """Apply ``patch`` to ``document`` atomically and return the patched copy.

    The patch is validated with :func:`parse_patch` first.  Operations then run
    in order on a deep copy of ``document``; the caller's document is never
    modified.  If any operation fails, :class:`JsonPatchError` is raised and
    no result is returned, so the original document is left untouched.

    Raises:
        JsonPatchError: for a malformed patch, a non-JSON ``document``, or an
            operation whose target is missing, out of range, or whose ``test``
            value differs.
    """
    operations = parse_patch(patch)
    _check_json_value(document, "document")
    working = copy.deepcopy(document)
    for position, operation in enumerate(operations):
        working = _apply_one(working, operation, position)
    return working
