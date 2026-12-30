"""Atomic RFC 6902 JSON Patch subset: ``add``, ``remove``, ``replace``, ``test``.

``apply_patch`` returns a new document and never changes its arguments.  The
whole patch is validated before any operation runs, operations run in order on
a private copy, and the first failure raises, so a partly patched document is
never visible.  Paths are RFC 6901 JSON Pointers.

Validation is strict and fail-closed:

* Documents and values hold only the types :func:`json.loads` produces
  (``dict`` with ``str`` keys, ``list``, ``str``, ``int``, finite ``float``,
  ``bool`` and ``None``), nested at most :data:`MAX_DEPTH` containers deep.
  A patched document must stay within that limit too.
* ``move``, ``copy`` and any other operation name are rejected.
* Unlike RFC 6902, which ignores them, members an operation does not define
  (including ``value`` on ``remove``) are rejected.
* The whole-document path ``""`` cannot be removed.

Object member order is preserved: ``replace``, or ``add`` on an existing
member, keeps its position and a new member goes last.  Only the standard
library is used.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

__all__ = [
    "MAX_DEPTH",
    "MISSING",
    "JsonPatchError",
    "JsonPatchTestFailed",
    "PatchOperation",
    "apply_patch",
    "parse_patch",
    "parse_pointer",
]

MAX_DEPTH = 100

_OPERATIONS = ("add", "remove", "replace", "test")
_BAD_ESCAPE_RE = re.compile(r"~(?![01])")
_INDEX_RE = re.compile(r"0|[1-9][0-9]*")


class JsonPatchError(ValueError):
    """A document, patch or pointer is invalid, or an operation cannot apply."""


class JsonPatchTestFailed(JsonPatchError):
    """A ``test`` operation found a value different from the expected one."""


class _Missing:
    def __repr__(self) -> str:
        return "MISSING"


MISSING = _Missing()
"""Marks a :class:`PatchOperation` without a ``value`` (``None`` is JSON null)."""


@dataclass(frozen=True)
class PatchOperation:
    """One validated patch operation."""

    op: str
    path: str
    value: object = MISSING

    def __post_init__(self) -> None:
        if type(self.op) is not str or self.op not in _OPERATIONS:
            raise JsonPatchError(f"unsupported operation: {self.op!r}")
        tokens = parse_pointer(self.path)
        if self.op == "remove":
            if self.value is not MISSING:
                raise JsonPatchError("'remove' does not take a value")
            if not tokens:
                raise JsonPatchError("cannot remove the whole document")
        elif self.value is MISSING:
            raise JsonPatchError(f"{self.op!r} requires a value")
        else:
            object.__setattr__(self, "value", _clone(self.value))


def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Split an RFC 6901 JSON Pointer into its unescaped reference tokens."""
    if type(pointer) is not str:
        raise JsonPatchError("path must be a string")
    if not pointer:
        return ()
    if not pointer.startswith("/"):
        raise JsonPatchError(f"path must be empty or start with '/': {pointer!r}")
    if _BAD_ESCAPE_RE.search(pointer):
        raise JsonPatchError(f"invalid '~' escape in path: {pointer!r}")
    return tuple(
        token.replace("~1", "/").replace("~0", "~")
        for token in pointer[1:].split("/")
    )


def parse_patch(patch: object) -> tuple[PatchOperation, ...]:
    """Validate a patch: a list or tuple of dicts or :class:`PatchOperation`.

    Errors name the zero-based position of the offending operation.
    """
    if not isinstance(patch, (list, tuple)):
        raise JsonPatchError("patch must be a list of operations")
    operations = []
    for index, item in enumerate(patch):
        try:
            operations.append(_parse_operation(item))
        except JsonPatchError as error:
            raise JsonPatchError(f"operation {index}: {error}") from error
    return tuple(operations)


def apply_patch(document: object, patch: object) -> object:
    """Return a copy of ``document`` with every operation of ``patch`` applied.

    Raises :class:`JsonPatchTestFailed` when a ``test`` does not match and
    :class:`JsonPatchError` for any other problem.
    """
    operations = parse_patch(patch)
    result = _clone(document)
    for index, operation in enumerate(operations):
        try:
            result = _apply(result, operation)
        except JsonPatchError as error:
            raise type(error)(f"operation {index}: {error}") from error
    return result


def _parse_operation(item: object) -> PatchOperation:
    if isinstance(item, PatchOperation):
        # Validate again: a list or dict value may have changed since creation.
        return PatchOperation(item.op, item.path, item.value)
    if type(item) is not dict:
        raise JsonPatchError("operation must be an object")
    unknown = [key for key in item if key not in ("op", "path", "value")]
    if unknown:
        raise JsonPatchError(f"unknown member: {unknown[0]!r}")
    for key in ("op", "path"):
        if key not in item:
            raise JsonPatchError(f"missing member: {key!r}")
    return PatchOperation(item["op"], item["path"], item.get("value", MISSING))


def _clone(value: object, depth: int = 0) -> object:
    """Validate ``value`` as JSON at ``depth`` and return an unshared copy."""
    if value is None or type(value) in (bool, int, str):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise JsonPatchError("numbers must be finite")
        return value
    if type(value) not in (dict, list):
        raise JsonPatchError(f"not a JSON value: {type(value).__name__}")
    # The depth limit also stops self-referencing containers.
    if depth >= MAX_DEPTH:
        raise JsonPatchError(f"nesting is deeper than {MAX_DEPTH}")
    if type(value) is list:
        return [_clone(item, depth + 1) for item in value]
    if any(type(key) is not str for key in value):
        raise JsonPatchError("object member names must be strings")
    return {key: _clone(item, depth + 1) for key, item in value.items()}


def _apply(document: object, operation: PatchOperation) -> object:
    """Apply one operation to the private ``document`` and return the root."""
    op = operation.op
    tokens = parse_pointer(operation.path)
    # Cloning at the target depth keeps the patched document within MAX_DEPTH.
    value = None if op == "remove" else _clone(operation.value, len(tokens))
    if not tokens:
        if op == "test":
            _check_equal(document, value, operation.path)
            return document
        return value

    parent = document
    for token in tokens[:-1]:
        parent = parent[_existing_key(parent, token, operation.path)]

    token = tokens[-1]
    if op == "add":
        if type(parent) is dict:
            parent[token] = value
        elif type(parent) is list:
            end = len(parent)
            position = end if token == "-" else _index(token, end, operation.path)
            parent.insert(position, value)
        else:
            raise JsonPatchError(f"path has no container: {operation.path!r}")
        return document

    key = _existing_key(parent, token, operation.path)
    if op == "remove":
        del parent[key]
    elif op == "replace":
        parent[key] = value
    else:
        _check_equal(parent[key], value, operation.path)
    return document


def _existing_key(container: object, token: str, path: str) -> str | int:
    if type(container) is dict:
        if token not in container:
            raise JsonPatchError(f"path does not exist: {path!r}")
        return token
    if type(container) is list:
        return _index(token, len(container) - 1, path)
    raise JsonPatchError(f"path does not exist: {path!r}")


def _index(token: str, maximum: int, path: str) -> int:
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index in path: {path!r}")
    # Compare lengths first: int() refuses extremely long digit strings.
    if len(token) > len(str(maximum)) or int(token) > maximum:
        raise JsonPatchError(f"array index out of range in path: {path!r}")
    return int(token)


def _check_equal(actual: object, expected: object, path: str) -> None:
    if not _json_equal(actual, expected):
        raise JsonPatchTestFailed(f"test failed at path: {path!r}")


def _json_equal(left: object, right: object) -> bool:
    """RFC 6902 equality: unlike ``==``, booleans never equal numbers."""
    if type(left) in (int, float):
        return type(right) in (int, float) and left == right
    if type(left) is not type(right):
        return False
    if type(left) is list:
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if type(left) is dict:
        return left.keys() == right.keys() and all(
            _json_equal(item, right[key]) for key, item in left.items()
        )
    return left == right
