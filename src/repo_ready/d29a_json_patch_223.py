"""Apply a subset of RFC 6902 JSON Patch with atomic rollback.

Pure standard library.  Supported operations are ``add``, ``remove``,
``replace`` and ``test``.  Paths are RFC 6901 JSON pointers.

:func:`apply_patch` never mutates its input.  Operations run in order against a
deep copy of the document; if any operation fails, the copy is discarded and a
:class:`JsonPatchError` (or its subclass :class:`JsonPatchTestError`) is raised,
so the caller never sees a partially applied patch.

Validation is strict: unknown operation members, unsupported operations,
malformed pointers, non-JSON values and non-finite numbers are rejected before
any operation runs.  Operations are applied in the order given, so the result
is deterministic.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

__all__ = [
    "OPERATIONS",
    "JsonPatchError",
    "JsonPatchTestError",
    "PatchOperation",
    "apply_patch",
    "parse_patch",
    "parse_pointer",
]

OPERATIONS: Final[tuple[str, ...]] = ("add", "remove", "replace", "test")
_ALLOWED_MEMBERS: Final[frozenset[str]] = frozenset({"op", "path", "value"})
_INDEX_RE: Final = re.compile(r"0|[1-9][0-9]*")
_BAD_ESCAPE_RE: Final = re.compile(r"~(?![01])")


_MISSING: Final = object()  # sentinel for an absent ``value`` member


class JsonPatchError(ValueError):
    """Raised for malformed patches, pointers, values or failed operations."""


class JsonPatchTestError(JsonPatchError):
    """Raised when a ``test`` operation does not match its target."""


@dataclass(frozen=True)
class PatchOperation:
    """One validated patch operation.

    ``value`` is :data:`_MISSING` for ``remove`` and set for the others.
    """

    op: str
    path: str
    value: Any = _MISSING


def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Split an RFC 6901 JSON pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"path must be a string, not {type(pointer).__name__}")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise JsonPatchError(f"invalid JSON pointer {pointer!r}: must be empty or start with '/'")
    tokens: list[str] = []
    for raw in pointer[1:].split("/"):
        if _BAD_ESCAPE_RE.search(raw):
            raise JsonPatchError(f"invalid JSON pointer {pointer!r}: bad '~' escape")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tuple(tokens)


def _check_json(value: Any, where: str) -> None:
    """Reject values that are not plain JSON data."""
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JsonPatchError(f"{where}: non-finite number is not JSON")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _check_json(item, f"{where}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise JsonPatchError(f"{where}: object keys must be strings")
            _check_json(item, f"{where}.{key}")
        return
    raise JsonPatchError(f"{where}: unsupported type {type(value).__name__}")


def _parse_operation(item: Any, index: int) -> PatchOperation:
    where = f"operation {index}"
    if isinstance(item, PatchOperation):
        record: dict[Any, Any] = {"op": item.op, "path": item.path}
        if item.value is not _MISSING:
            record["value"] = item.value
    elif isinstance(item, Mapping):
        record = dict(item)
    else:
        raise JsonPatchError(f"{where}: must be a mapping or PatchOperation")

    unknown = {str(key) for key in record} - _ALLOWED_MEMBERS
    if unknown:
        raise JsonPatchError(f"{where}: unknown members {sorted(unknown)}")

    op = record.get("op")
    if op not in OPERATIONS:
        raise JsonPatchError(f"{where}: unsupported op {op!r}")
    if "path" not in record:
        raise JsonPatchError(f"{where}: missing 'path'")
    path = record["path"]
    try:
        parse_pointer(path)
    except JsonPatchError as exc:
        raise JsonPatchError(f"{where}: {exc}") from exc

    if op == "remove":
        if "value" in record:
            raise JsonPatchError(f"{where}: 'remove' takes no value")
        return PatchOperation(op=op, path=path)

    if "value" not in record:
        raise JsonPatchError(f"{where}: '{op}' requires a value")
    value = record["value"]
    _check_json(value, f"{where} value")
    return PatchOperation(op=op, path=path, value=value)


def parse_patch(patch: Any) -> tuple[PatchOperation, ...]:
    """Validate a patch document (a list of operations) and return typed operations."""
    if not isinstance(patch, (list, tuple)):
        raise JsonPatchError(f"patch must be a list of operations, not {type(patch).__name__}")
    return tuple(_parse_operation(item, index) for index, item in enumerate(patch))


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values strictly: ``true`` never equals ``1``."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    return type(left) is type(right) and left == right


def _require_container(container: Any) -> None:
    if not isinstance(container, (dict, list)):
        raise JsonPatchError(f"cannot address into {type(container).__name__}")


def _array_index(token: str, items: list[Any], *, end: bool = False) -> int:
    """Return a valid index into ``items``; ``end`` allows ``-`` and len(items)."""
    if end and token == "-":
        return len(items)
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r}")
    index = int(token)
    limit = len(items) + 1 if end else len(items)
    if index >= limit:
        raise JsonPatchError(f"array index {index} out of range")
    return index


def _existing_key(container: Any, token: str) -> str | int:
    _require_container(container)
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"path not found: key {token!r}")
        return token
    return _array_index(token, container)


def _get(root: Any, tokens: tuple[str, ...]) -> Any:
    node = root
    for token in tokens:
        node = node[_existing_key(node, token)]
    return node


def _apply_one(root: Any, operation: PatchOperation) -> Any:
    """Apply one validated operation in place and return the new root."""
    tokens = parse_pointer(operation.path)
    if operation.op == "test":
        try:
            found = _get(root, tokens)
        except JsonPatchError as exc:
            raise JsonPatchTestError(str(exc)) from exc
        if not _json_equal(found, operation.value):
            raise JsonPatchTestError(f"value at {operation.path!r} does not match")
        return root

    value = copy.deepcopy(operation.value)
    if not tokens:
        if operation.op == "remove":
            raise JsonPatchError("cannot remove the whole document")
        return value

    parent = _get(root, tokens[:-1])
    _require_container(parent)
    key = tokens[-1]
    if operation.op == "add":
        if isinstance(parent, dict):
            parent[key] = value
        else:
            parent.insert(_array_index(key, parent, end=True), value)
    elif operation.op == "replace":
        parent[_existing_key(parent, key)] = value
    else:
        del parent[_existing_key(parent, key)]
    return root


def apply_patch(document: Any, patch: list[Any] | tuple[Any, ...]) -> Any:
    """Return ``document`` with ``patch`` applied; the input is never modified.

    The patch is validated first, then applied to a deep copy.  Any failure
    raises :class:`JsonPatchError` (or :class:`JsonPatchTestError` for a failed
    ``test``) and the partial result is discarded, which is the rollback.
    """
    _check_json(document, "document")
    operations = parse_patch(patch)
    working = copy.deepcopy(document)
    for position, operation in enumerate(operations):
        try:
            working = _apply_one(working, operation)
        except JsonPatchError as exc:
            raise type(exc)(
                f"operation {position} ({operation.op} {operation.path!r}) failed: {exc}"
            ) from exc
    return working
