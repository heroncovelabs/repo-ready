"""JSON Patch (RFC 6902) subset: ``add``, ``remove``, ``replace`` and ``test``.

``parse_patch`` validates a raw patch document (a list of operation objects)
into immutable :class:`PatchOperation` records, and ``apply_patch`` applies
them to a deep copy of the target document.  Application is atomic: if any
operation fails, :class:`JsonPatchError` is raised and the caller's document
is left untouched, so a partially applied patch is never observable.

Validation is strict.  Operation objects must carry exactly the members their
operation requires, JSON Pointers (RFC 6901) must be well formed, array
indices must be canonical decimal integers, and every document and value must
be plain JSON data (``None``, ``bool``, ``int``, finite ``float``, ``str``,
``list`` and ``dict`` with ``str`` keys).  The ``move`` and ``copy``
operations are not supported and are rejected.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

SUPPORTED_OPS = ("add", "remove", "replace", "test")

_REQUIRED_MEMBERS = {
    "add": frozenset({"op", "path", "value"}),
    "remove": frozenset({"op", "path"}),
    "replace": frozenset({"op", "path", "value"}),
    "test": frozenset({"op", "path", "value"}),
}
_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_ESCAPE_RE = re.compile(r"~(?![01])")


class JsonPatchError(ValueError):
    """Raised for a malformed patch or an operation that cannot be applied.

    ``index`` is the position of the offending operation in the patch, or
    ``None`` when the error is not tied to a single operation.
    """

    def __init__(self, message: str, index: int | None = None) -> None:
        if index is not None:
            message = f"operation {index}: {message}"
        super().__init__(message)
        self.index = index


@dataclass(frozen=True)
class PatchOperation:
    """One validated patch operation.

    ``tokens`` is the decoded JSON Pointer of ``path``.  ``value`` is ``None``
    for ``remove`` operations, which carry no value.
    """

    op: str
    path: str
    tokens: tuple[str, ...]
    value: Any = None

    def __post_init__(self) -> None:
        if self.op not in SUPPORTED_OPS:
            raise JsonPatchError(f"unsupported op {self.op!r}")
        if self.tokens != parse_pointer(self.path):
            raise JsonPatchError("tokens do not match path")
        if self.op == "remove":
            if not self.tokens:
                raise JsonPatchError("cannot remove the document root")
            if self.value is not None:
                raise JsonPatchError("remove takes no value")
        _validate_json(self.value, "value")


def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Decode an RFC 6901 JSON Pointer into its reference tokens.

    The empty string refers to the whole document and yields ``()``.  Any
    other pointer must start with ``/``; ``~`` must be followed by ``0`` or
    ``1``.  Raises ``JsonPatchError`` for a malformed pointer.
    """
    if not isinstance(pointer, str):
        raise JsonPatchError("pointer must be a string")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise JsonPatchError("pointer must be empty or start with '/'")
    if _ESCAPE_RE.search(pointer):
        raise JsonPatchError("pointer has an invalid '~' escape")
    return tuple(
        token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")
    )


def parse_patch(patch: object) -> tuple[PatchOperation, ...]:
    """Validate a raw patch document and return its operations in order.

    ``patch`` must be a list of mappings.  Each mapping must contain exactly
    the members required by its operation (``op`` and ``path``, plus
    ``value`` for ``add``, ``replace`` and ``test``).  Values are deep-copied
    so later changes to ``patch`` do not affect the parsed operations.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    return tuple(_parse_operation(raw, index) for index, raw in enumerate(patch))


def apply_patch(document: Any, patch: object) -> Any:
    """Apply ``patch`` to a copy of ``document`` and return the result.

    ``patch`` may be a raw patch list or a tuple of :class:`PatchOperation`
    as returned by :func:`parse_patch`.  Operations run in order against a deep copy, so
    ``document`` is never modified; on the first failing operation a
    ``JsonPatchError`` naming its index is raised and no result is produced.
    """
    _validate_json(document, "document")
    if isinstance(patch, tuple) and all(isinstance(op, PatchOperation) for op in patch):
        operations = patch
    else:
        operations = parse_patch(patch)

    result = copy.deepcopy(document)
    for index, operation in enumerate(operations):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(str(exc), index) from None
    return result


def _parse_operation(raw: object, index: int) -> PatchOperation:
    if not isinstance(raw, Mapping):
        raise JsonPatchError("operation must be an object", index)
    op = raw.get("op")
    if not isinstance(op, str):
        raise JsonPatchError("'op' must be a string", index)
    if op not in _REQUIRED_MEMBERS:
        raise JsonPatchError(f"unsupported op {op!r}", index)

    keys = set(raw)
    required = _REQUIRED_MEMBERS[op]
    missing = sorted(required - keys)
    if missing:
        raise JsonPatchError(f"missing member(s): {', '.join(missing)}", index)
    unexpected = keys - required
    if unexpected:
        names = sorted(repr(key) for key in unexpected)
        raise JsonPatchError(f"unexpected member(s): {', '.join(names)}", index)

    path = raw["path"]
    try:
        return PatchOperation(
            op=op,
            path=path,
            tokens=parse_pointer(path),
            value=copy.deepcopy(raw.get("value")),
        )
    except JsonPatchError as exc:
        raise JsonPatchError(str(exc), index) from None


def _apply_operation(document: Any, operation: PatchOperation) -> Any:
    tokens = operation.tokens
    value = copy.deepcopy(operation.value)
    if not tokens:
        if operation.op == "test":
            if not _json_equal(document, value):
                raise JsonPatchError("test failed at ''")
            return document
        # add and replace at the root substitute the whole document.
        return value

    parent = _resolve(document, tokens[:-1], operation.path)
    key = tokens[-1]
    if isinstance(parent, dict):
        if operation.op == "add":
            parent[key] = value
        elif key not in parent:
            raise JsonPatchError(f"path {operation.path!r} does not exist")
        elif operation.op == "remove":
            del parent[key]
        elif operation.op == "replace":
            parent[key] = value
        elif not _json_equal(parent[key], value):
            raise JsonPatchError(f"test failed at {operation.path!r}")
    elif isinstance(parent, list):
        if operation.op == "add":
            position = len(parent) if key == "-" else _array_index(key, operation.path)
            if position > len(parent):
                raise JsonPatchError(f"index out of range in {operation.path!r}")
            parent.insert(position, value)
            return document
        position = _array_index(key, operation.path)
        if position >= len(parent):
            raise JsonPatchError(f"index out of range in {operation.path!r}")
        if operation.op == "remove":
            del parent[position]
        elif operation.op == "replace":
            parent[position] = value
        elif not _json_equal(parent[position], value):
            raise JsonPatchError(f"test failed at {operation.path!r}")
    else:
        raise JsonPatchError(f"parent of {operation.path!r} is not a container")
    return document


def _resolve(document: Any, tokens: tuple[str, ...], path: str) -> Any:
    target = document
    for token in tokens:
        if isinstance(target, dict):
            if token not in target:
                raise JsonPatchError(f"path {path!r} does not exist")
            target = target[token]
        elif isinstance(target, list):
            position = _array_index(token, path)
            if position >= len(target):
                raise JsonPatchError(f"index out of range in {path!r}")
            target = target[position]
        else:
            raise JsonPatchError(f"path {path!r} does not exist")
    return target


def _array_index(token: str, path: str) -> int:
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index in {path!r}")
    return int(token)


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values, keeping booleans distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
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


def _validate_json(value: Any, label: str, _active: frozenset[int] = frozenset()) -> None:
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JsonPatchError(f"{label} contains a non-finite number")
        return
    if isinstance(value, (list, dict)):
        if id(value) in _active:
            raise JsonPatchError(f"{label} contains a reference cycle")
        active = _active | {id(value)}
        if isinstance(value, list):
            for item in value:
                _validate_json(item, label, active)
            return
        for key, item in value.items():
            if not isinstance(key, str):
                raise JsonPatchError(f"{label} has a non-string object key")
            _validate_json(item, label, active)
        return
    raise JsonPatchError(f"{label} contains unsupported type {type(value).__name__}")
