"""Apply a subset of RFC 6902 JSON Patch to JSON documents (variant d30b-203).

Pure standard library.  Supported operations are ``add``, ``remove``,
``replace`` and ``test``; paths are RFC 6901 JSON Pointers.

:func:`parse_patch` validates a raw patch (a list of mappings) strictly and
returns typed :class:`PatchOperation` records:

- every operation must be a mapping with exactly the members its ``op``
  allows: ``op`` and ``path`` always, plus ``value`` for ``add``, ``replace``
  and ``test``; unknown members are refused;
- ``path`` must be a well-formed JSON Pointer (empty, or starting with ``/``,
  with ``~`` only in the escapes ``~0`` and ``~1``);
- values must be JSON: ``None``, ``bool``, ``int``, finite ``float``, ``str``,
  lists, and dicts with string keys.

:func:`apply_patch` applies the operations in order to a copy of the
document.  The patch is atomic: if any operation fails, a
:class:`JsonPatchError` naming the failing operation is raised and the input
document is left untouched, so no partial result is ever observable.

Array indices must be ``0`` or a decimal without leading zeros; ``-`` (the
end of the array) is accepted only as the target of ``add``.  ``test``
compares JSON values: booleans never equal numbers, and ``1`` equals ``1.0``.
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
_END_OF_ARRAY = "-"


class JsonPatchError(ValueError):
    """A patch is malformed or one of its operations cannot be applied.

    ``index`` is the position of the offending operation in the patch, or
    ``None`` when the patch as a whole is invalid.
    """

    def __init__(self, message: str, index: int | None = None) -> None:
        prefix = f"operation {index}: " if index is not None else ""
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
    """Split an RFC 6901 JSON Pointer into its unescaped reference tokens."""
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
    """Validate a raw patch and return its operations in order."""
    if isinstance(patch, (str, bytes)) or not isinstance(patch, Sequence):
        raise JsonPatchError(f"patch must be a list of operations, got {type(patch).__name__}")
    return tuple(_parse_operation(raw, index) for index, raw in enumerate(patch))


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any]]) -> Any:
    """Return the result of applying ``patch`` to ``document``.

    The input document is never modified; on any failure a
    :class:`JsonPatchError` is raised and no partial result is returned.
    """
    try:
        _check_json(document, "document")
    except JsonPatchError as exc:
        raise JsonPatchError(str(exc)) from None
    operations = parse_patch(patch)
    result = copy.deepcopy(document)
    for index, operation in enumerate(operations):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(str(exc), index) from None
    return result


def _parse_operation(raw: Any, index: int) -> PatchOperation:
    if not isinstance(raw, Mapping):
        raise JsonPatchError(f"must be a mapping, got {type(raw).__name__}", index)
    op = raw.get("op")
    if not isinstance(op, str) or op not in OPERATIONS:
        raise JsonPatchError(f"'op' must be one of {', '.join(OPERATIONS)}, got {op!r}", index)
    allowed = {"op", "path", "value"} if op in _VALUE_OPERATIONS else {"op", "path"}
    unknown = sorted(str(key) for key in raw if key not in allowed)
    if unknown:
        raise JsonPatchError(f"unexpected member(s) for {op!r}: {', '.join(unknown)}", index)
    if "path" not in raw:
        raise JsonPatchError("missing 'path'", index)
    try:
        tokens = parse_pointer(raw["path"])
    except JsonPatchError as exc:
        raise JsonPatchError(str(exc), index) from None
    if op == "remove" and not tokens:
        raise JsonPatchError("cannot remove the document root", index)
    value = None
    if op in _VALUE_OPERATIONS:
        if "value" not in raw:
            raise JsonPatchError(f"missing 'value' for {op!r}", index)
        try:
            _check_json(raw["value"], "value")
        except JsonPatchError as exc:
            raise JsonPatchError(str(exc), index) from None
        value = copy.deepcopy(raw["value"])
    return PatchOperation(op=op, path=raw["path"], tokens=tokens, value=value)


def _check_json(value: Any, where: str) -> None:
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JsonPatchError(f"{where} contains a non-finite number {value!r}")
        return
    if isinstance(value, list):
        for position, item in enumerate(value):
            _check_json(item, f"{where}[{position}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise JsonPatchError(f"{where} has a non-string key {key!r}")
            _check_json(item, f"{where}[{key!r}]")
        return
    raise JsonPatchError(f"{where} is not a JSON value: {type(value).__name__}")


def _apply_operation(document: Any, operation: PatchOperation) -> Any:
    if not operation.tokens:
        if operation.op == "test":
            _test(document, operation)
            return document
        # ``add`` and ``replace`` at the root swap the whole document.
        return copy.deepcopy(operation.value)
    parent = _resolve(document, operation.tokens[:-1], operation.path)
    key = operation.tokens[-1]
    if isinstance(parent, dict):
        _apply_to_object(parent, key, operation)
    elif isinstance(parent, list):
        _apply_to_array(parent, key, operation)
    else:
        raise JsonPatchError(f"path {operation.path!r} has a scalar parent")
    return document


def _apply_to_object(parent: dict[str, Any], key: str, operation: PatchOperation) -> None:
    if operation.op == "add":
        parent[key] = copy.deepcopy(operation.value)
        return
    if key not in parent:
        raise JsonPatchError(f"path {operation.path!r} does not exist")
    if operation.op == "remove":
        del parent[key]
    elif operation.op == "replace":
        parent[key] = copy.deepcopy(operation.value)
    else:
        _test(parent[key], operation)


def _apply_to_array(parent: list[Any], key: str, operation: PatchOperation) -> None:
    if operation.op == "add" and key == _END_OF_ARRAY:
        parent.append(copy.deepcopy(operation.value))
        return
    if not _ARRAY_INDEX.fullmatch(key):
        raise JsonPatchError(f"path {operation.path!r} has an invalid array index {key!r}")
    position = int(key)
    limit = len(parent) if operation.op == "add" else len(parent) - 1
    if position > limit:
        raise JsonPatchError(f"path {operation.path!r} index {position} is out of range")
    if operation.op == "add":
        parent.insert(position, copy.deepcopy(operation.value))
    elif operation.op == "remove":
        del parent[position]
    elif operation.op == "replace":
        parent[position] = copy.deepcopy(operation.value)
    else:
        _test(parent[position], operation)


def _resolve(document: Any, tokens: tuple[str, ...], path: str) -> Any:
    target = document
    for token in tokens:
        if isinstance(target, dict):
            if token not in target:
                raise JsonPatchError(f"path {path!r} does not exist")
            target = target[token]
        elif isinstance(target, list):
            if not _ARRAY_INDEX.fullmatch(token) or int(token) >= len(target):
                raise JsonPatchError(f"path {path!r} does not exist")
            target = target[int(token)]
        else:
            raise JsonPatchError(f"path {path!r} does not exist")
    return target


def _test(actual: Any, operation: PatchOperation) -> None:
    if not _json_equal(actual, operation.value):
        raise JsonPatchError(f"test failed at {operation.path!r}")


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
