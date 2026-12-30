"""RFC 6902 JSON Patch subset (variant d30a-143): add, remove, replace, test.

``parse_patch`` validates a raw patch document (a list of operation objects)
into immutable :class:`PatchOperation` records, and ``apply_patch`` applies
them to a JSON document.  Application is atomic: operations run against a
private deep copy, so when any operation fails the caller's document is left
untouched and a :class:`JsonPatchError` naming the failing operation index is
raised.

Validation is strict.  Operation objects may only carry the members their
operation defines, JSON Pointers (RFC 6901) must be well formed, array
indices must be canonical non-negative decimals (``"-"`` is only accepted as
the append position of ``add``), and values must be plain JSON: ``None``,
``bool``, ``int``, finite ``float``, ``str``, ``list`` and ``dict`` with
string keys, without reference cycles.

``test`` compares values with JSON semantics: booleans never equal numbers,
integers and floats compare numerically, and object member order is ignored.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

SUPPORTED_OPS = ("add", "remove", "replace", "test")

_VALUE_OPS = frozenset({"add", "replace", "test"})
_ARRAY_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_TOKEN_RE = re.compile(r"(?:[^~]|~[01])*")
_MISSING = object()


class JsonPatchError(ValueError):
    """Raised for malformed patches, pointers, values or failed operations."""


@dataclass(frozen=True)
class PatchOperation:
    """One validated patch operation.

    ``tokens`` holds the decoded reference tokens of ``path``.  ``value`` is
    only meaningful when ``has_value`` is true (``add``, ``replace``,
    ``test``).
    """

    op: str
    path: str
    tokens: tuple[str, ...]
    value: Any = None
    has_value: bool = False


def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Decode an RFC 6901 JSON Pointer into its reference tokens.

    The empty string addresses the whole document and yields ``()``.  Any
    other pointer must start with ``/``; ``~`` is only valid as ``~0``
    (literal ``~``) or ``~1`` (literal ``/``).
    """
    if not isinstance(pointer, str):
        raise JsonPatchError("pointer must be a string")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise JsonPatchError("pointer must be empty or start with '/'")
    tokens = []
    for raw in pointer[1:].split("/"):
        if not _TOKEN_RE.fullmatch(raw):
            raise JsonPatchError("pointer contains an invalid '~' escape")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tuple(tokens)


def validate_json_value(value: Any) -> None:
    """Raise :class:`JsonPatchError` unless ``value`` is a plain JSON value."""
    _validate_json(value, set())


def parse_patch(patch: Sequence[Mapping[str, Any]]) -> tuple[PatchOperation, ...]:
    """Validate a raw patch document and return its operations in order.

    An empty list is a valid patch with no operations.
    """
    if isinstance(patch, (str, bytes, bytearray)) or not isinstance(patch, Sequence):
        raise JsonPatchError("patch must be a list of operation objects")
    return tuple(_parse_operation(index, raw) for index, raw in enumerate(patch))


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any]]) -> Any:
    """Apply ``patch`` to ``document`` and return the patched document.

    ``document`` is never mutated.  If any operation fails, nothing is
    applied and :class:`JsonPatchError` is raised with the operation index.
    """
    validate_json_value(document)
    operations = parse_patch(patch)
    result = copy.deepcopy(document)
    for index, operation in enumerate(operations):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index} ({operation.op}) failed: {exc}") from None
    return result


def json_equal(left: Any, right: Any) -> bool:
    """Compare two JSON values with JSON (not Python) equality semantics."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, str) and isinstance(right, str):
        return left == right
    if left is None or right is None:
        return left is None and right is None
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            json_equal(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            json_equal(left[key], right[key]) for key in left
        )
    return False


def _parse_operation(index: int, raw: Any) -> PatchOperation:
    if not isinstance(raw, Mapping):
        raise JsonPatchError(f"operation {index} must be an object")
    op = raw.get("op", _MISSING)
    if op is _MISSING:
        raise JsonPatchError(f"operation {index} is missing 'op'")
    if not isinstance(op, str) or op not in SUPPORTED_OPS:
        raise JsonPatchError(f"operation {index} has an unsupported 'op'")
    allowed = {"op", "path", "value"} if op in _VALUE_OPS else {"op", "path"}
    unknown = sorted(str(key) for key in raw if key not in allowed)
    if unknown:
        raise JsonPatchError(f"operation {index} has unexpected members: {', '.join(unknown)}")
    path = raw.get("path", _MISSING)
    if path is _MISSING:
        raise JsonPatchError(f"operation {index} is missing 'path'")
    try:
        tokens = parse_pointer(path)
    except JsonPatchError as exc:
        raise JsonPatchError(f"operation {index} has an invalid 'path': {exc}") from None
    if op == "remove" and not tokens:
        raise JsonPatchError(f"operation {index} cannot remove the document root")
    if op not in _VALUE_OPS:
        return PatchOperation(op=op, path=path, tokens=tokens)
    if "value" not in raw:
        raise JsonPatchError(f"operation {index} is missing 'value'")
    value = raw["value"]
    try:
        validate_json_value(value)
    except JsonPatchError as exc:
        raise JsonPatchError(f"operation {index} has an invalid 'value': {exc}") from None
    return PatchOperation(op=op, path=path, tokens=tokens, value=value, has_value=True)


def _validate_json(value: Any, active: set[int]) -> None:
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JsonPatchError("numbers must be finite")
        return
    if not isinstance(value, (list, dict)):
        raise JsonPatchError(f"unsupported JSON type {type(value).__name__}")
    if id(value) in active:
        raise JsonPatchError("value contains a reference cycle")
    active.add(id(value))
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise JsonPatchError("object keys must be strings")
            _validate_json(item, active)
    else:
        for item in value:
            _validate_json(item, active)
    active.discard(id(value))


def _apply_operation(document: Any, operation: PatchOperation) -> Any:
    if not operation.tokens:
        if operation.op == "test":
            _check_equal(document, operation.value)
            return document
        return copy.deepcopy(operation.value)
    parent = _resolve(document, operation.tokens[:-1])
    key = operation.tokens[-1]
    if operation.op == "add":
        _add(parent, key, copy.deepcopy(operation.value))
    elif operation.op == "remove":
        _remove(parent, key)
    elif operation.op == "replace":
        _replace(parent, key, copy.deepcopy(operation.value))
    else:
        _check_equal(_child(parent, key), operation.value)
    return document


def _resolve(document: Any, tokens: tuple[str, ...]) -> Any:
    target = document
    for token in tokens:
        target = _child(target, token)
    return target


def _child(container: Any, token: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError("path does not exist")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(container, token, allow_end=False)]
    raise JsonPatchError("path traverses a non-container value")


def _add(container: Any, token: str, value: Any) -> None:
    if isinstance(container, dict):
        container[token] = value
    elif isinstance(container, list):
        if token == "-":
            container.append(value)
        else:
            container.insert(_array_index(container, token, allow_end=True), value)
    else:
        raise JsonPatchError("parent of path is not a container")


def _remove(container: Any, token: str) -> None:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError("path does not exist")
        del container[token]
    elif isinstance(container, list):
        del container[_array_index(container, token, allow_end=False)]
    else:
        raise JsonPatchError("parent of path is not a container")


def _replace(container: Any, token: str, value: Any) -> None:
    _child(container, token)
    if isinstance(container, dict):
        container[token] = value
    else:
        container[int(token)] = value


def _array_index(array: list[Any], token: str, *, allow_end: bool) -> int:
    if not _ARRAY_INDEX_RE.fullmatch(token):
        raise JsonPatchError("array index must be a non-negative integer without leading zeros")
    limit = len(array) if allow_end else len(array) - 1
    # Compare digit counts first so huge tokens never reach int().
    if len(token) > len(str(len(array))) or int(token) > limit:
        raise JsonPatchError("array index is out of range")
    return int(token)


def _check_equal(actual: Any, expected: Any) -> None:
    if not json_equal(actual, expected):
        raise JsonPatchError("test value does not match")
