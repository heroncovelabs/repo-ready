"""Apply a subset of RFC 6902 JSON Patch (variant d28f-063).

Pure standard library.  :func:`apply_patch` takes a JSON document (built from
``dict`` with ``str`` keys, ``list``, ``str``, ``int``, finite ``float``,
``bool`` and ``None``) and a patch, a sequence of operation mappings with:

- ``op``: one of ``add``, ``remove``, ``replace`` or ``test``, required;
- ``path``: an RFC 6901 JSON Pointer to the target location, required;
- ``value``: the JSON value to add, substitute or compare, required for
  ``add``, ``replace`` and ``test``.

Other members of an operation are ignored, as RFC 6902 requires.  The whole
patch is validated by :func:`parse_patch` before any operation runs, and the
operations are applied in order to a deep copy of the document, so the update
is atomic: either every operation succeeds and the patched copy is returned,
or :class:`JsonPatchError` is raised and the caller's document is untouched.

``test`` compares values by JSON semantics: ``1`` equals ``1.0``, but ``true``
does not equal ``1``, and object member order is irrelevant.
"""

from __future__ import annotations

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

#: Supported operation names, in RFC 6902 order.
OPERATIONS = ("add", "remove", "replace", "test")

_VALUE_OPERATIONS = frozenset({"add", "replace", "test"})
_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_MISSING = object()


class JsonPatchError(ValueError):
    """A malformed patch or an operation that cannot be applied.

    ``index`` is the position of the offending operation in the patch, or
    ``None`` when the patch as a whole is malformed.
    """

    def __init__(self, message: str, index: int | None = None) -> None:
        prefix = "" if index is None else f"operation {index}: "
        super().__init__(prefix + message)
        self.index = index


@dataclass(frozen=True)
class PatchOperation:
    """One validated patch operation; ``value`` is ``None`` for ``remove``."""

    op: str
    path: str
    tokens: tuple[str, ...]
    value: Any = None


def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Split an RFC 6901 JSON Pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    tokens = []
    for raw in pointer[1:].split("/"):
        if re.search(r"~(?![01])", raw):
            raise JsonPatchError(f"pointer {pointer!r} has an invalid '~' escape")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tuple(tokens)


def parse_patch(patch: Sequence[Mapping[str, Any]]) -> tuple[PatchOperation, ...]:
    """Validate every operation of ``patch`` and return them in order."""
    if isinstance(patch, (str, bytes)) or not isinstance(patch, Sequence):
        raise JsonPatchError(f"patch must be a sequence of operations, got {type(patch).__name__}")
    return tuple(_parse_operation(record, index) for index, record in enumerate(patch))


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any]]) -> Any:
    """Return a patched deep copy of ``document``; the input is never modified."""
    _check_json(document, "document")
    operations = parse_patch(patch)
    result = copy.deepcopy(document)
    for index, operation in enumerate(operations):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(str(exc), index) from None
    return result


def _parse_operation(record: Any, index: int) -> PatchOperation:
    if not isinstance(record, Mapping):
        raise JsonPatchError(f"must be an object, got {type(record).__name__}", index)
    op = record.get("op", _MISSING)
    if op is _MISSING:
        raise JsonPatchError("missing 'op'", index)
    if not isinstance(op, str) or op not in OPERATIONS:
        raise JsonPatchError(f"unsupported op {op!r}; expected one of {', '.join(OPERATIONS)}", index)
    path = record.get("path", _MISSING)
    if path is _MISSING:
        raise JsonPatchError("missing 'path'", index)
    try:
        tokens = parse_pointer(path)
    except JsonPatchError as exc:
        raise JsonPatchError(str(exc), index) from None
    value = record.get("value", _MISSING)
    if op not in _VALUE_OPERATIONS:
        return PatchOperation(op=op, path=path, tokens=tokens)
    if value is _MISSING:
        raise JsonPatchError(f"{op!r} requires 'value'", index)
    try:
        _check_json(value, "value")
    except JsonPatchError as exc:
        raise JsonPatchError(str(exc), index) from None
    return PatchOperation(op=op, path=path, tokens=tokens, value=copy.deepcopy(value))


def _check_json(value: Any, where: str) -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JsonPatchError(f"{where} contains non-finite number {value!r}")
        return
    if isinstance(value, list):
        for item in value:
            _check_json(item, where)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise JsonPatchError(f"{where} contains non-string key {key!r}")
            _check_json(item, where)
        return
    raise JsonPatchError(f"{where} contains non-JSON type {type(value).__name__}")


def _apply_operation(document: Any, operation: PatchOperation) -> Any:
    if not operation.tokens:
        return _apply_to_root(document, operation)
    parent = _resolve(document, operation.tokens[:-1], operation.path)
    key = operation.tokens[-1]
    value = copy.deepcopy(operation.value)
    if isinstance(parent, dict):
        if operation.op != "add" and key not in parent:
            raise JsonPatchError(f"path {operation.path!r} does not exist")
        if operation.op == "remove":
            del parent[key]
        elif operation.op == "test":
            _test(parent[key], value, operation.path)
        else:
            parent[key] = value
    elif isinstance(parent, list):
        position = _array_index(parent, key, operation)
        if operation.op == "add":
            parent.insert(position, value)
        elif operation.op == "remove":
            del parent[position]
        elif operation.op == "replace":
            parent[position] = value
        else:
            _test(parent[position], value, operation.path)
    else:
        raise JsonPatchError(f"path {operation.path!r} has a scalar parent")
    return document


def _apply_to_root(document: Any, operation: PatchOperation) -> Any:
    if operation.op == "remove":
        raise JsonPatchError("cannot remove the document root")
    if operation.op == "test":
        _test(document, operation.value, operation.path)
        return document
    return copy.deepcopy(operation.value)


def _resolve(document: Any, tokens: tuple[str, ...], path: str) -> Any:
    target = document
    for token in tokens:
        if isinstance(target, dict) and token in target:
            target = target[token]
        elif isinstance(target, list) and _ARRAY_INDEX.fullmatch(token) and int(token) < len(target):
            target = target[int(token)]
        else:
            raise JsonPatchError(f"path {path!r} does not exist")
    return target


def _array_index(array: list[Any], token: str, operation: PatchOperation) -> int:
    if token == "-" and operation.op == "add":
        return len(array)
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPatchError(f"path {operation.path!r} has invalid array index {token!r}")
    position = int(token)
    limit = len(array) if operation.op == "add" else len(array) - 1
    if position > limit:
        raise JsonPatchError(f"path {operation.path!r} index {position} is out of range")
    return position


def _test(actual: Any, expected: Any, path: str) -> None:
    if not _json_equal(actual, expected):
        raise JsonPatchError(f"test failed at {path!r}: {actual!r} != {expected!r}")


def _json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    return type(left) is type(right) and left == right
