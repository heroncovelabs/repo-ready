"""Apply a subset of RFC 6902 JSON Patch (variant d30a-223).

Pure standard library.  :func:`apply_patch` applies a sequence of operations
to a JSON document made of ``dict``, ``list``, ``str``, ``int``, finite
``float``, ``bool`` and ``None`` values.  Supported operations:

- ``add``: insert a member or array element (``-`` appends), or replace the
  whole document when the path is the root ``""``;
- ``remove``: delete an existing member or array element;
- ``replace``: overwrite an existing member, array element or the root;
- ``test``: check that the target equals ``value``; ``1`` equals ``1.0``
  but booleans never equal numbers, and object member order is ignored.

Paths are RFC 6901 JSON Pointers.  Array indices must be ``0`` or an ASCII
decimal without leading zeros.  Members other than ``op``, ``path`` and
``value`` are ignored, as RFC 6902 requires.

The whole patch is validated before anything is applied, and operations run
in order against a deep copy of the document.  Application is atomic: if any
operation fails a :class:`JsonPatchError` naming its index is raised and the
caller's document is left untouched.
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
_BAD_ESCAPE = re.compile(r"~(?![01])")


class JsonPatchError(ValueError):
    """A malformed patch or document, or an operation that cannot apply.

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
    """One validated operation; ``value`` is ``None`` for ``remove``."""

    op: str
    path: str
    value: Any = None

    def __post_init__(self) -> None:
        if not isinstance(self.op, str) or self.op not in OPERATIONS:
            raise JsonPatchError(
                f"unsupported op {self.op!r}; expected one of {', '.join(OPERATIONS)}"
            )
        if self.op not in _VALUE_OPERATIONS and self.value is not None:
            raise JsonPatchError(f"{self.op!r} does not take a value")
        parse_pointer(self.path)
        _check_json(self.value, "value", set())

    @property
    def tokens(self) -> tuple[str, ...]:
        """The decoded reference tokens of :attr:`path`."""
        return parse_pointer(self.path)


def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Split an RFC 6901 JSON Pointer into decoded reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"path must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise JsonPatchError(f"path {pointer!r} must be empty or start with '/'")
    if _BAD_ESCAPE.search(pointer):
        raise JsonPatchError(f"path {pointer!r} has an invalid '~' escape")
    return tuple(
        token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")
    )


def parse_patch(patch: Sequence[Mapping[str, Any] | PatchOperation]) -> tuple[PatchOperation, ...]:
    """Validate every record of ``patch`` and return the operations in order."""
    if isinstance(patch, (str, bytes)) or not isinstance(patch, Sequence):
        raise JsonPatchError(
            f"patch must be a sequence of operations, got {type(patch).__name__}"
        )
    return tuple(_parse_operation(record, index) for index, record in enumerate(patch))


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any] | PatchOperation]) -> Any:
    """Return a patched copy of ``document``; the original is never modified."""
    operations = parse_patch(patch)
    _check_json(document, "document", set())
    result = copy.deepcopy(document)
    for index, operation in enumerate(operations):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(str(exc), index) from None
    return result


def _parse_operation(record: Mapping[str, Any] | PatchOperation, index: int) -> PatchOperation:
    if isinstance(record, PatchOperation):
        return record
    if not isinstance(record, Mapping):
        raise JsonPatchError(
            f"operation must be an object, got {type(record).__name__}", index
        )
    if "op" not in record:
        raise JsonPatchError("missing 'op'", index)
    if "path" not in record:
        raise JsonPatchError("missing 'path'", index)
    op, path, value = record["op"], record["path"], None
    if isinstance(op, str) and op in _VALUE_OPERATIONS:
        if "value" not in record:
            raise JsonPatchError(f"missing 'value' for {op!r}", index)
        value = record["value"]
    try:
        return PatchOperation(op, path, value)
    except JsonPatchError as exc:
        raise JsonPatchError(str(exc), index) from None


def _check_json(value: Any, where: str, active: set[int]) -> None:
    """Reject anything that is not a finite, acyclic JSON value."""
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JsonPatchError(f"{where} holds non-finite number {value!r}")
        return
    if not isinstance(value, (dict, list)):
        raise JsonPatchError(f"{where} holds non-JSON type {type(value).__name__}")
    if id(value) in active:
        raise JsonPatchError(f"{where} contains a reference cycle")
    active.add(id(value))
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise JsonPatchError(f"{where} has non-string key {key!r}")
            _check_json(item, where, active)
    else:
        for item in value:
            _check_json(item, where, active)
    active.discard(id(value))


def _json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    return type(left) is type(right) and left == right


def _array_index(token: str, size: int, path: str) -> int:
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r} in path {path!r}")
    position = int(token)
    if position >= size:
        raise JsonPatchError(f"array index {position} out of range in path {path!r}")
    return position


def _resolve(document: Any, tokens: tuple[str, ...], path: str) -> Any:
    node = document
    for token in tokens:
        if isinstance(node, dict):
            if token not in node:
                raise JsonPatchError(f"member {token!r} not found in path {path!r}")
            node = node[token]
        elif isinstance(node, list):
            node = node[_array_index(token, len(node), path)]
        else:
            raise JsonPatchError(f"cannot traverse a scalar in path {path!r}")
    return node


def _apply_operation(document: Any, operation: PatchOperation) -> Any:
    op, path, tokens = operation.op, operation.path, operation.tokens
    if not tokens:
        if op == "remove":
            raise JsonPatchError("cannot remove the document root")
        if op == "test":
            _test(document, operation)
            return document
        return copy.deepcopy(operation.value)

    parent = _resolve(document, tokens[:-1], path)
    key = tokens[-1]
    if isinstance(parent, dict):
        if op != "add" and key not in parent:
            raise JsonPatchError(f"member {key!r} not found in path {path!r}")
        target: Any = key
    elif isinstance(parent, list):
        if op == "add" and key == "-":
            parent.append(copy.deepcopy(operation.value))
            return document
        target = _array_index(key, len(parent) + (op == "add"), path)
    else:
        raise JsonPatchError(f"cannot traverse a scalar in path {path!r}")

    if op == "add" and isinstance(parent, list):
        parent.insert(target, copy.deepcopy(operation.value))
    elif op in ("add", "replace"):
        parent[target] = copy.deepcopy(operation.value)
    elif op == "remove":
        del parent[target]
    else:
        _test(parent[target], operation)
    return document


def _test(actual: Any, operation: PatchOperation) -> None:
    if not _json_equal(actual, operation.value):
        raise JsonPatchError(f"test failed: value at {operation.path!r} does not match")
