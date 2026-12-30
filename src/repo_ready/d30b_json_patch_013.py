"""RFC 6902 JSON Patch subset: ``add``, ``remove``, ``replace`` and ``test``.

Patches are applied atomically: the input document is never mutated.  All
operations run against a deep copy, and the copy is returned only when every
operation succeeds.  Any failure raises :class:`JsonPatchError` and leaves the
caller's document untouched (the rollback is simply discarding the copy).

Paths are RFC 6901 JSON Pointers.  ``""`` addresses the whole document, and
``~1`` / ``~0`` escape ``/`` and ``~`` inside a reference token.  Array
indices must be canonical decimal integers (no signs, no leading zeros).
The ``-`` token appends when used by ``add`` on an array.

Documents and values must be JSON data: ``dict`` with ``str`` keys, ``list``,
``str``, ``int``, finite ``float``, ``bool`` and ``None``.  Equality for the
``test`` operation is JSON equality, so ``true`` never equals ``1``.

Only the Python standard library is used; results are deterministic.
"""

import copy
import math
import re
from dataclasses import dataclass
from typing import Any

__all__ = [
    "SUPPORTED_OPS",
    "JsonPatchError",
    "PatchOperation",
    "apply_patch",
    "parse_operations",
    "parse_pointer",
]

SUPPORTED_OPS = ("add", "remove", "replace", "test")
_VALUE_OPS = frozenset({"add", "replace", "test"})
_ALLOWED_KEYS = frozenset({"op", "path", "value"})
_INDEX_RE = re.compile(r"0|[1-9][0-9]*")


class JsonPatchError(ValueError):
    """Raised for malformed patches, invalid pointers and failed operations."""


@dataclass(frozen=True)
class PatchOperation:
    """One validated patch operation.

    ``value`` is ``None`` for ``remove`` and holds the operand for the other
    operations (including an explicit JSON ``null``).
    """

    op: str
    path: str
    value: Any = None


def _check_json(value: Any, where: str) -> None:
    """Raise ``JsonPatchError`` unless ``value`` is plain JSON data."""
    if value is None or isinstance(value, (bool, str, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JsonPatchError(f"{where}: non-finite float is not JSON")
        return
    if isinstance(value, list):
        for position, item in enumerate(value):
            _check_json(item, f"{where}[{position}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise JsonPatchError(f"{where}: object key must be str, got {type(key).__name__}")
            _check_json(item, f"{where}.{key}")
        return
    raise JsonPatchError(f"{where}: unsupported type {type(value).__name__}")


def parse_pointer(pointer: Any) -> list[str]:
    """Split an RFC 6901 JSON Pointer into unescaped reference tokens.

    ``""`` yields no tokens (the whole document).  Any other pointer must
    start with ``/``, and ``~`` may only appear as ``~0`` or ``~1``.
    """
    if not isinstance(pointer, str):
        raise JsonPatchError(f"path must be a str, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"invalid JSON pointer {pointer!r}: must start with '/'")
    tokens = []
    for raw in pointer[1:].split("/"):
        if re.search(r"~(?![01])", raw) or raw.endswith("~"):
            raise JsonPatchError(f"invalid escape in JSON pointer {pointer!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def parse_operations(patch: Any) -> list[PatchOperation]:
    """Validate a patch document (a list of operation objects).

    Raises ``JsonPatchError`` for a non-list patch, a non-object operation,
    an unknown or missing ``op``, a non-string ``path``, unknown members, a
    missing ``value`` for ``add``/``replace``/``test``, or a ``value`` given
    to ``remove``.
    """
    if not isinstance(patch, list):
        raise JsonPatchError(f"patch must be a list, got {type(patch).__name__}")
    operations = []
    for index, record in enumerate(patch):
        where = f"operation {index}"
        if not isinstance(record, dict):
            raise JsonPatchError(f"{where}: must be an object, got {type(record).__name__}")
        unknown = set(record) - _ALLOWED_KEYS
        if unknown:
            raise JsonPatchError(f"{where}: unknown members {sorted(unknown)!r}")
        op = record.get("op")
        if not isinstance(op, str) or op not in SUPPORTED_OPS:
            raise JsonPatchError(f"{where}: unsupported op {op!r}")
        if "path" not in record:
            raise JsonPatchError(f"{where}: missing path")
        path = record["path"]
        parse_pointer(path)
        if op in _VALUE_OPS:
            if "value" not in record:
                raise JsonPatchError(f"{where}: {op} requires a value")
            _check_json(record["value"], f"{where} value")
            operations.append(PatchOperation(op, path, record["value"]))
        else:
            if "value" in record:
                raise JsonPatchError(f"{where}: remove takes no value")
            operations.append(PatchOperation(op, path))
    return operations


def _index(container: list, token: str, *, allow_end: bool) -> int:
    """Convert an array reference token to an index into ``container``."""
    if allow_end and token == "-":
        return len(container)
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r}")
    position = int(token)
    limit = len(container) if allow_end else len(container) - 1
    if position > limit or (not allow_end and position < 0):
        raise JsonPatchError(f"array index {position} out of range for length {len(container)}")
    return position


def _step(container: Any, token: str, path: str) -> Any:
    """Return the child of ``container`` named by ``token`` (must exist)."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"path {path!r}: member {token!r} does not exist")
        return container[token]
    if isinstance(container, list):
        return container[_index(container, token, allow_end=False)]
    raise JsonPatchError(f"path {path!r}: cannot descend into a scalar value")


def _resolve(document: Any, tokens: list[str], path: str) -> Any:
    """Return the value addressed by ``tokens`` (must exist)."""
    current = document
    for token in tokens:
        current = _step(current, token, path)
    return current


def _json_equal(left: Any, right: Any) -> bool:
    """JSON equality: booleans never equal numbers, and 1 equals 1.0."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if type(left) is not type(right):
        return False
    if isinstance(left, list):
        return len(left) == len(right) and all(_json_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    return left == right


def _apply_add(document: Any, tokens: list[str], value: Any, path: str) -> Any:
    if not tokens:
        return copy.deepcopy(value)
    parent = _resolve(document, tokens[:-1], path)
    last = tokens[-1]
    if isinstance(parent, dict):
        parent[last] = copy.deepcopy(value)
    elif isinstance(parent, list):
        parent.insert(_index(parent, last, allow_end=True), copy.deepcopy(value))
    else:
        raise JsonPatchError(f"path {path!r}: cannot add into a scalar value")
    return document


def _apply_remove(document: Any, tokens: list[str], path: str) -> Any:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _resolve(document, tokens[:-1], path)
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPatchError(f"path {path!r}: member {last!r} does not exist")
        del parent[last]
    elif isinstance(parent, list):
        del parent[_index(parent, last, allow_end=False)]
    else:
        raise JsonPatchError(f"path {path!r}: cannot remove from a scalar value")
    return document


def _apply_replace(document: Any, tokens: list[str], value: Any, path: str) -> Any:
    if not tokens:
        return copy.deepcopy(value)
    parent = _resolve(document, tokens[:-1], path)
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPatchError(f"path {path!r}: member {last!r} does not exist")
        parent[last] = copy.deepcopy(value)
    elif isinstance(parent, list):
        parent[_index(parent, last, allow_end=False)] = copy.deepcopy(value)
    else:
        raise JsonPatchError(f"path {path!r}: cannot replace inside a scalar value")
    return document


def _apply_test(document: Any, tokens: list[str], value: Any, path: str) -> Any:
    actual = _resolve(document, tokens, path)
    if not _json_equal(actual, value):
        raise JsonPatchError(f"test failed at path {path!r}")
    return document


_HANDLERS = {
    "add": _apply_add,
    "remove": _apply_remove,
    "replace": _apply_replace,
    "test": _apply_test,
}


def apply_patch(document: Any, patch: Any) -> Any:
    """Apply an RFC 6902 patch to ``document`` and return the patched copy.

    The input ``document`` and ``patch`` are never mutated.  Operations run in
    order against a deep copy; if any operation fails, ``JsonPatchError`` is
    raised and no partial result escapes (the caller's document is intact).

    Raises:
        JsonPatchError: for a malformed patch, a non-JSON document, an invalid
            pointer, or any failed operation (missing target, bad index,
            failed ``test``, removing the root).
    """
    _check_json(document, "document")
    operations = parse_operations(patch)
    working = copy.deepcopy(document)
    for operation in operations:
        tokens = parse_pointer(operation.path)
        handler = _HANDLERS[operation.op]
        if operation.op in _VALUE_OPS:
            working = handler(working, tokens, operation.value, operation.path)
        else:
            working = handler(working, tokens, operation.path)
    return working
