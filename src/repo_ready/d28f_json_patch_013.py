"""JSON Patch (RFC 6902) subset with atomic application (variant d28f-013).

Supported operations are ``add``, ``remove``, ``replace`` and ``test``.
Paths are JSON Pointers (RFC 6901).  ``move`` and ``copy`` are rejected.

Validation is strict: every operation must be a mapping with exactly the
members its operation needs, values must be JSON-compatible, and array
indices must be canonical decimal integers.  A patch is applied to a deep
copy of the document, so a failing operation leaves the caller's document
untouched and no partially applied result is ever returned.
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
_BAD_ESCAPE_RE = re.compile(r"~(?![01])")


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or cannot be applied."""


@dataclass(frozen=True)
class PatchOperation:
    """One validated patch operation; ``value`` is ``None`` for ``remove``."""

    op: str
    path: tuple[str, ...]
    value: Any = None


def parse_pointer(pointer: object) -> tuple[str, ...]:
    """Split a JSON Pointer into unescaped reference tokens.

    The empty string addresses the whole document and yields ``()``.
    """
    if not isinstance(pointer, str):
        raise JsonPatchError("path must be a string")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise JsonPatchError("path must be empty or start with '/'")
    tokens = []
    for raw in pointer[1:].split("/"):
        if _BAD_ESCAPE_RE.search(raw):
            raise JsonPatchError("path contains an invalid '~' escape")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tuple(tokens)


def parse_patch(patch: object) -> tuple[PatchOperation, ...]:
    """Validate a raw patch document and return its operations in order."""
    if isinstance(patch, (str, bytes)) or not isinstance(patch, Sequence):
        raise JsonPatchError("patch must be a list of operations")
    return tuple(_parse_operation(index, raw) for index, raw in enumerate(patch))


def apply_patch(document: Any, patch: object) -> Any:
    """Return ``document`` with ``patch`` applied, without mutating it.

    Either every operation succeeds or :class:`JsonPatchError` is raised and
    the input document is left exactly as it was.
    """
    _check_json_value(document, "document")
    operations = parse_patch(patch)
    result = copy.deepcopy(document)
    for index, operation in enumerate(operations):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index} ({operation.op}): {exc}") from None
    return result


def _parse_operation(index: int, raw: object) -> PatchOperation:
    prefix = f"operation {index}"
    if not isinstance(raw, Mapping):
        raise JsonPatchError(f"{prefix}: must be an object")
    op = raw.get("op")
    if not isinstance(op, str):
        raise JsonPatchError(f"{prefix}: 'op' must be a string")
    if op not in SUPPORTED_OPS:
        raise JsonPatchError(f"{prefix}: unsupported op {op!r}")
    if "path" not in raw:
        raise JsonPatchError(f"{prefix}: missing 'path'")
    allowed = {"op", "path", "value"} if op in _VALUE_OPS else {"op", "path"}
    extra = sorted(str(key) for key in raw if key not in allowed)
    if extra:
        raise JsonPatchError(f"{prefix}: unexpected members {extra}")
    try:
        path = parse_pointer(raw["path"])
    except JsonPatchError as exc:
        raise JsonPatchError(f"{prefix}: {exc}") from None
    if op not in _VALUE_OPS:
        return PatchOperation(op=op, path=path)
    if "value" not in raw:
        raise JsonPatchError(f"{prefix}: missing 'value'")
    value = raw["value"]
    _check_json_value(value, f"{prefix}: value")
    return PatchOperation(op=op, path=path, value=copy.deepcopy(value))


def _check_json_value(value: object, label: str) -> None:
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JsonPatchError(f"{label} contains a non-finite number")
        return
    if isinstance(value, list):
        for item in value:
            _check_json_value(item, label)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise JsonPatchError(f"{label} contains a non-string key")
            _check_json_value(item, label)
        return
    raise JsonPatchError(f"{label} contains a non-JSON type {type(value).__name__}")


def _apply_operation(document: Any, operation: PatchOperation) -> Any:
    path, op = operation.path, operation.op
    if not path:
        if op == "remove":
            raise JsonPatchError("cannot remove the document root")
        if op == "test":
            _test(document, operation.value)
            return document
        return copy.deepcopy(operation.value)

    parent = _resolve(document, path[:-1])
    token = path[-1]
    value = copy.deepcopy(operation.value)
    if isinstance(parent, dict):
        if op != "add" and token not in parent:
            raise JsonPatchError(f"member {token!r} does not exist")
        if op == "remove":
            del parent[token]
        elif op == "test":
            _test(parent[token], operation.value)
        else:
            parent[token] = value
    elif isinstance(parent, list):
        if op == "add":
            position = len(parent) if token == "-" else _array_index(token, len(parent) + 1)
            parent.insert(position, value)
        else:
            position = _array_index(token, len(parent))
            if op == "remove":
                del parent[position]
            elif op == "test":
                _test(parent[position], operation.value)
            else:
                parent[position] = value
    else:
        raise JsonPatchError("parent of target is not a container")
    return document


def _resolve(document: Any, tokens: tuple[str, ...]) -> Any:
    node = document
    for token in tokens:
        if isinstance(node, dict):
            if token not in node:
                raise JsonPatchError(f"member {token!r} does not exist")
            node = node[token]
        elif isinstance(node, list):
            node = node[_array_index(token, len(node))]
        else:
            raise JsonPatchError("path traverses a non-container value")
    return node


def _array_index(token: str, limit: int) -> int:
    """Parse a canonical array index and require ``0 <= index < limit``."""
    if not token.isascii() or not token.isdigit() or (len(token) > 1 and token[0] == "0"):
        raise JsonPatchError(f"invalid array index {token!r}")
    index = int(token)
    if index >= limit:
        raise JsonPatchError(f"array index {index} out of range")
    return index


def _test(actual: Any, expected: Any) -> None:
    if not _json_equal(actual, expected):
        raise JsonPatchError("test failed: value does not match")


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values, keeping booleans distinct from numbers."""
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
