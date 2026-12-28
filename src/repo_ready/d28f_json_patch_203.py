"""Apply an RFC 6902 JSON Patch subset (variant d28f-203).

Pure standard library.  Supported operations are ``add``, ``remove``,
``replace`` and ``test``; paths are RFC 6901 JSON Pointers.

:func:`parse_patch` validates a raw patch (a sequence of mappings) into
:class:`PatchOperation` records, and :func:`apply_patch` applies them in
order.  Application is atomic: the patch runs against a deep copy of the
document, so the caller's document is never mutated and, if any operation
fails, a :class:`JsonPatchError` naming the failing operation index is
raised and nothing is returned.

Values must be JSON-compatible: ``None``, ``bool``, ``int``, finite
``float``, ``str``, lists of values, and dicts with ``str`` keys.  The
``test`` operation compares with JSON semantics, so ``True`` does not equal
``1`` while ``1`` equals ``1.0``.  Members other than ``op``, ``path`` and
``value`` are ignored, as RFC 6902 requires.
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

_BAD_ESCAPE = re.compile(r"~(?![01])")


class JsonPatchError(ValueError):
    """Raised for a malformed patch or an operation that cannot be applied."""

    def __init__(self, message: str, index: int | None = None) -> None:
        if index is not None:
            message = f"operation {index}: {message}"
        super().__init__(message)
        self.index = index


@dataclass(frozen=True)
class PatchOperation:
    """One validated patch operation; ``value`` is ``None`` for ``remove``."""

    op: str
    path: str
    tokens: tuple[str, ...]
    value: Any = None


def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Split a JSON Pointer into unescaped reference tokens.

    ``""`` addresses the whole document and yields ``()``.
    """
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    tokens = []
    for raw in pointer[1:].split("/"):
        if _BAD_ESCAPE.search(raw):
            raise JsonPatchError(f"pointer {pointer!r} has an invalid '~' escape")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tuple(tokens)


def parse_patch(patch: Sequence[Mapping[str, Any]]) -> tuple[PatchOperation, ...]:
    """Validate a raw patch into :class:`PatchOperation` records, in order."""
    if isinstance(patch, (str, bytes)) or not isinstance(patch, Sequence):
        raise JsonPatchError(f"patch must be a sequence, got {type(patch).__name__}")
    return tuple(_parse_operation(raw, index) for index, raw in enumerate(patch))


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any]]) -> Any:
    """Return a patched copy of ``document``; the input is never mutated.

    Raises :class:`JsonPatchError` if the patch is malformed or any operation
    fails, in which case no partial result is exposed.
    """
    _check_json_value(document, "document")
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
    if op not in OPERATIONS:
        raise JsonPatchError(f"unsupported op {op!r}; expected one of {OPERATIONS}", index)
    if "path" not in raw:
        raise JsonPatchError("missing 'path'", index)
    path = raw["path"]
    try:
        tokens = parse_pointer(path)
        value = None
        if op in _VALUE_OPERATIONS:
            if "value" not in raw:
                raise JsonPatchError(f"{op!r} requires 'value'")
            value = raw["value"]
            _check_json_value(value, "value")
    except JsonPatchError as exc:
        raise JsonPatchError(str(exc), index) from None
    return PatchOperation(op=op, path=path, tokens=tokens, value=copy.deepcopy(value))


def _check_json_value(value: Any, where: str) -> None:
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JsonPatchError(f"{where} contains non-finite number {value!r}")
        return
    if isinstance(value, list):
        for item in value:
            _check_json_value(item, where)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise JsonPatchError(f"{where} has non-string key {key!r}")
            _check_json_value(item, where)
        return
    raise JsonPatchError(f"{where} contains non-JSON type {type(value).__name__}")


def _apply_operation(document: Any, operation: PatchOperation) -> Any:
    tokens = operation.tokens
    if not tokens:
        if operation.op == "remove":
            raise JsonPatchError("cannot remove the document root")
        if operation.op == "test":
            _test(document, operation)
            return document
        return copy.deepcopy(operation.value)

    parent = _resolve(document, tokens[:-1], operation.path)
    key = tokens[-1]
    if operation.op == "add":
        _add(parent, key, copy.deepcopy(operation.value), operation.path)
    elif operation.op == "remove":
        _remove(parent, key, operation.path)
    elif operation.op == "replace":
        _replace(parent, key, copy.deepcopy(operation.value), operation.path)
    else:
        _test(_child(parent, key, operation.path), operation)
    return document


def _resolve(document: Any, tokens: tuple[str, ...], path: str) -> Any:
    target = document
    for token in tokens:
        target = _child(target, token, path)
    return target


def _child(container: Any, token: str, path: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"path {path!r}: member {token!r} not found")
        return container[token]
    if isinstance(container, list):
        return container[_index(container, token, path, allow_end=False)]
    raise JsonPatchError(f"path {path!r}: cannot traverse into {type(container).__name__}")


def _index(array: list[Any], token: str, path: str, *, allow_end: bool) -> int:
    if token == "-":
        if allow_end:
            return len(array)
        raise JsonPatchError(f"path {path!r}: '-' is only valid for 'add'")
    if not token.isascii() or not token.isdigit() or (len(token) > 1 and token[0] == "0"):
        raise JsonPatchError(f"path {path!r}: invalid array index {token!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPatchError(f"path {path!r}: index {index} out of range")
    return index


def _add(parent: Any, key: str, value: Any, path: str) -> None:
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        parent.insert(_index(parent, key, path, allow_end=True), value)
    else:
        raise JsonPatchError(f"path {path!r}: cannot add into {type(parent).__name__}")


def _remove(parent: Any, key: str, path: str) -> None:
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"path {path!r}: member {key!r} not found")
        del parent[key]
    elif isinstance(parent, list):
        del parent[_index(parent, key, path, allow_end=False)]
    else:
        raise JsonPatchError(f"path {path!r}: cannot remove from {type(parent).__name__}")


def _replace(parent: Any, key: str, value: Any, path: str) -> None:
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"path {path!r}: member {key!r} not found")
        parent[key] = value
    elif isinstance(parent, list):
        parent[_index(parent, key, path, allow_end=False)] = value
    else:
        raise JsonPatchError(f"path {path!r}: cannot replace in {type(parent).__name__}")


def _test(actual: Any, operation: PatchOperation) -> None:
    if not _json_equal(actual, operation.value):
        raise JsonPatchError(
            f"path {operation.path!r}: test failed, expected {operation.value!r}, got {actual!r}"
        )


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
