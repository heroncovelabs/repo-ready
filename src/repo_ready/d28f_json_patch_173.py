"""Apply a subset of RFC 6902 JSON Patch (variant d28f-173).

``apply_patch(document, patch)`` applies the ``add``, ``remove``, ``replace``
and ``test`` operations in order and returns the patched document.  The
patch is atomic: every operation runs against a private deep copy, so when
any operation fails a :class:`JsonPatchError` is raised and the caller's
document is left exactly as it was.  The input is never mutated, even on
success.

Validation is strict and happens before anything is applied:

* ``patch`` must be a list or tuple of mappings, each with a string ``op``
  and a string ``path``; ``value`` is required for ``add``, ``replace`` and
  ``test``.  Other members are ignored, as RFC 6902 section 4 requires.
* ``move`` and ``copy`` (and any other operation name) are rejected.
* Paths are RFC 6901 JSON Pointers: ``""`` or ``/``-separated tokens with
  ``~0`` and ``~1`` escapes; any other ``~`` sequence is malformed.
* Values and the document must be JSON-compatible: ``None``, ``bool``,
  ``int``, finite ``float``, ``str``, lists and dicts with string keys.

Array indices are decimal without leading zeros.  ``add`` accepts an index
up to the array length, or ``-`` to append; ``remove`` and ``replace`` need
an existing element.  ``test`` compares with JSON semantics, so ``True`` does
not equal ``1`` and ``1`` equals ``1.0``.  Only the standard library is used.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "SUPPORTED_OPS",
    "JsonPatchError",
    "PatchOperation",
    "PatchTestFailed",
    "apply_patch",
    "format_pointer",
    "parse_patch",
    "parse_pointer",
]

SUPPORTED_OPS: tuple[str, ...] = ("add", "remove", "replace", "test")
_VALUE_OPS = frozenset({"add", "replace", "test"})


class JsonPatchError(ValueError):
    """Raised for malformed patches, bad pointers or failed operations."""


class PatchTestFailed(JsonPatchError):
    """Raised when a ``test`` operation does not match the document."""


@dataclass(frozen=True)
class PatchOperation:
    """One validated patch operation.

    ``tokens`` is the decoded JSON Pointer; ``value`` is ``None`` for
    ``remove`` (check ``op`` rather than ``value`` to tell them apart).
    """

    op: str
    path: str
    tokens: tuple[str, ...]
    value: Any = None


def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Decode an RFC 6901 JSON Pointer into its reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    tokens = []
    for raw in pointer[1:].split("/"):
        index = raw.find("~")
        while index != -1:
            if raw[index + 1 : index + 2] not in ("0", "1"):
                raise JsonPatchError(f"pointer {pointer!r} has an invalid '~' escape")
            index = raw.find("~", index + 2)
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tuple(tokens)


def format_pointer(tokens: Sequence[str]) -> str:
    """Encode reference tokens as an RFC 6901 JSON Pointer."""
    if isinstance(tokens, str):
        raise JsonPatchError("tokens must be a sequence of strings, not a string")
    parts = []
    for token in tokens:
        if not isinstance(token, str):
            raise JsonPatchError(f"token must be a string, got {type(token).__name__}")
        parts.append("/" + token.replace("~", "~0").replace("/", "~1"))
    return "".join(parts)


def parse_patch(patch: Sequence[Mapping[str, Any]]) -> tuple[PatchOperation, ...]:
    """Validate a raw patch document and return its operations in order."""
    if not isinstance(patch, (list, tuple)):
        raise JsonPatchError(f"patch must be a list of operations, got {type(patch).__name__}")
    return tuple(_parse_operation(index, raw) for index, raw in enumerate(patch))


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any]]) -> Any:
    """Apply ``patch`` to a copy of ``document`` and return the result.

    Raises :class:`JsonPatchError` (or :class:`PatchTestFailed`) without
    touching ``document`` when validation or any operation fails.
    """
    _check_json(document, "document")
    operations = parse_patch(patch)
    result = copy.deepcopy(document)
    for index, operation in enumerate(operations):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise type(exc)(f"operation {index} ({operation.op} {operation.path!r}): {exc}") from None
    return result


def _parse_operation(index: int, raw: object) -> PatchOperation:
    where = f"operation {index}"
    if not isinstance(raw, Mapping):
        raise JsonPatchError(f"{where} must be an object, got {type(raw).__name__}")
    op = raw.get("op")
    if not isinstance(op, str):
        raise JsonPatchError(f"{where} needs a string 'op' member")
    if op not in SUPPORTED_OPS:
        raise JsonPatchError(f"{where} has unsupported op {op!r}")
    path = raw.get("path")
    if not isinstance(path, str):
        raise JsonPatchError(f"{where} needs a string 'path' member")
    try:
        tokens = parse_pointer(path)
    except JsonPatchError as exc:
        raise JsonPatchError(f"{where}: {exc}") from None
    if op not in _VALUE_OPS:
        return PatchOperation(op=op, path=path, tokens=tokens)
    if "value" not in raw:
        raise JsonPatchError(f"{where} ({op}) needs a 'value' member")
    value = raw["value"]
    _check_json(value, f"{where} value")
    return PatchOperation(op=op, path=path, tokens=tokens, value=copy.deepcopy(value))


def _check_json(value: Any, where: str) -> None:
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JsonPatchError(f"{where} contains a non-finite number")
        return
    if isinstance(value, list):
        for item in value:
            _check_json(item, where)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise JsonPatchError(f"{where} has a non-string key {key!r}")
            _check_json(item, where)
        return
    raise JsonPatchError(f"{where} contains a non-JSON value of type {type(value).__name__}")


def _apply_operation(document: Any, operation: PatchOperation) -> Any:
    if not operation.tokens:
        if operation.op == "remove":
            raise JsonPatchError("cannot remove the whole document")
        if operation.op == "test":
            _test(document, operation.value)
            return document
        return copy.deepcopy(operation.value)

    parent = _resolve(document, operation.tokens[:-1])
    key = operation.tokens[-1]
    if operation.op == "test":
        _test(_child(parent, key), operation.value)
    elif isinstance(parent, dict):
        _apply_to_object(parent, key, operation)
    elif isinstance(parent, list):
        _apply_to_array(parent, key, operation)
    else:
        raise JsonPatchError(f"parent of {key!r} is not a container")
    return document


def _apply_to_object(parent: dict[str, Any], key: str, operation: PatchOperation) -> None:
    if operation.op != "add" and key not in parent:
        raise JsonPatchError(f"member {key!r} does not exist")
    if operation.op == "remove":
        del parent[key]
    else:
        parent[key] = copy.deepcopy(operation.value)


def _apply_to_array(parent: list[Any], key: str, operation: PatchOperation) -> None:
    if operation.op == "add":
        position = len(parent) if key == "-" else _array_index(key, len(parent) + 1)
        parent.insert(position, copy.deepcopy(operation.value))
        return
    position = _array_index(key, len(parent))
    if operation.op == "remove":
        del parent[position]
    else:
        parent[position] = copy.deepcopy(operation.value)


def _resolve(document: Any, tokens: Sequence[str]) -> Any:
    current = document
    for token in tokens:
        current = _child(current, token)
    return current


def _child(container: Any, token: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} does not exist")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(token, len(container))]
    raise JsonPatchError(f"cannot descend into a scalar with token {token!r}")


def _array_index(token: str, limit: int) -> int:
    """Return ``token`` as an index in ``range(limit)`` or raise."""
    if not token.isdecimal() or not token.isascii() or (len(token) > 1 and token[0] == "0"):
        raise JsonPatchError(f"invalid array index {token!r}")
    position = int(token)
    if position >= limit:
        raise JsonPatchError(f"array index {position} is out of range")
    return position


def _test(actual: Any, expected: Any) -> None:
    if not _json_equal(actual, expected):
        raise PatchTestFailed(f"value {actual!r} does not equal {expected!r}")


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
