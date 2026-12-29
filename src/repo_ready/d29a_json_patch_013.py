"""RFC 6902 JSON Patch subset (``add``, ``remove``, ``replace``, ``test``).

``parse_patch`` turns raw operation records into validated
:class:`PatchOperation` values, and ``apply_patch`` applies them to a JSON
document.  Paths are RFC 6901 JSON Pointers, decoded by ``parse_pointer``.

Application is atomic: the document is copied before the first operation runs
and the input is never mutated, so if any operation fails (including a failed
``test``) the caller still holds the untouched original and nothing partial
escapes.  Validation is strict: records must carry exactly the members their
operation defines, values must be JSON-compatible (``None``, ``bool``,
``int``, finite ``float``, ``str``, ``list`` and ``dict`` with ``str`` keys),
and array indices must be canonical decimal integers.  Object key order is
preserved and new keys are appended, so identical input always yields
identical output.  Only the standard library is used.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "InvalidPatchError",
    "JsonPatchError",
    "OPERATIONS",
    "PatchApplyError",
    "PatchOperation",
    "PatchTestError",
    "apply_patch",
    "format_pointer",
    "parse_operation",
    "parse_patch",
    "parse_pointer",
]

OPERATIONS = ("add", "remove", "replace", "test")

_REQUIRED_MEMBERS = {
    "add": frozenset({"op", "path", "value"}),
    "remove": frozenset({"op", "path"}),
    "replace": frozenset({"op", "path", "value"}),
    "test": frozenset({"op", "path", "value"}),
}
_ARRAY_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_ESCAPE_RE = re.compile(r"~(?![01])")
_APPEND_TOKEN = "-"
_MISSING = object()


class JsonPatchError(ValueError):
    """Base class for every error raised by this module."""


class InvalidPatchError(JsonPatchError):
    """A patch, operation record, pointer or value is malformed."""


class PatchApplyError(JsonPatchError):
    """A well-formed operation cannot be applied to the document."""


class PatchTestError(PatchApplyError):
    """A ``test`` operation found a value different from the expected one."""


@dataclass(frozen=True)
class PatchOperation:
    """One validated patch operation.

    ``tokens`` is the decoded form of ``path``; ``value`` is ``None`` for
    ``remove`` (which carries no value).
    """

    op: str
    path: str
    tokens: tuple[str, ...]
    value: Any = None

    def to_record(self) -> dict[str, Any]:
        """Return the raw RFC 6902 record for this operation."""
        record: dict[str, Any] = {"op": self.op, "path": self.path}
        if self.op != "remove":
            record["value"] = self.value
        return record


def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Decode an RFC 6901 JSON Pointer into its reference tokens.

    ``""`` is the whole document.  Any other pointer must start with ``/``,
    and ``~`` must be followed by ``0`` or ``1``.
    """
    if not isinstance(pointer, str):
        raise InvalidPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise InvalidPatchError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens = pointer[1:].split("/")
    for token in tokens:
        if _ESCAPE_RE.search(token):
            raise InvalidPatchError(f"invalid '~' escape in pointer: {pointer!r}")
    return tuple(token.replace("~1", "/").replace("~0", "~") for token in tokens)


def format_pointer(tokens: Sequence[str]) -> str:
    """Encode reference tokens as an RFC 6901 JSON Pointer."""
    if isinstance(tokens, str):
        raise InvalidPatchError("tokens must be a sequence of strings, not a string")
    parts = []
    for token in tokens:
        if not isinstance(token, str):
            raise InvalidPatchError(f"pointer token must be a string, got {type(token).__name__}")
        parts.append("/" + token.replace("~", "~0").replace("/", "~1"))
    return "".join(parts)


def parse_operation(record: Mapping[str, Any]) -> PatchOperation:
    """Validate one raw operation record such as ``{"op": "add", ...}``."""
    if not isinstance(record, Mapping):
        raise InvalidPatchError(f"operation must be an object, got {type(record).__name__}")
    op = record.get("op", _MISSING)
    if op is _MISSING:
        raise InvalidPatchError("operation is missing 'op'")
    if not isinstance(op, str) or op not in _REQUIRED_MEMBERS:
        raise InvalidPatchError(f"unsupported op {op!r}; expected one of {', '.join(OPERATIONS)}")
    members = set(record)
    expected = _REQUIRED_MEMBERS[op]
    missing = sorted(expected - members)
    if missing:
        raise InvalidPatchError(f"{op} operation is missing {', '.join(map(repr, missing))}")
    unexpected = sorted(map(repr, members - expected))
    if unexpected:
        raise InvalidPatchError(f"{op} operation has unexpected members {', '.join(unexpected)}")
    path = record["path"]
    tokens = parse_pointer(path)
    value = _copy_json(record["value"], "value") if "value" in expected else None
    return PatchOperation(op=op, path=path, tokens=tokens, value=value)


def parse_patch(patch: Sequence[Mapping[str, Any] | PatchOperation]) -> tuple[PatchOperation, ...]:
    """Validate a whole patch (a list of operation records), in order.

    :class:`PatchOperation` items are re-validated through their record form.
    """
    if isinstance(patch, (str, bytes, bytearray)) or not isinstance(patch, Sequence):
        raise InvalidPatchError(f"patch must be a list of operations, got {type(patch).__name__}")
    operations = []
    for index, record in enumerate(patch):
        if isinstance(record, PatchOperation):
            record = record.to_record()
        try:
            operations.append(parse_operation(record))
        except InvalidPatchError as exc:
            raise InvalidPatchError(f"operation {index}: {exc}") from None
    return tuple(operations)


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any] | PatchOperation]) -> Any:
    """Apply ``patch`` to ``document`` and return the patched copy.

    The whole patch is validated before anything is applied, and ``document``
    is never mutated: on any failure the error propagates and the caller's
    document is exactly as it was.
    """
    operations = parse_patch(patch)
    result = _copy_json(document, "document")
    for index, operation in enumerate(operations):
        try:
            result = _apply_operation(result, operation)
        except PatchApplyError as exc:
            raise type(exc)(f"operation {index} ({operation.op} {operation.path!r}): {exc}") from None
    return result


def _apply_operation(document: Any, operation: PatchOperation) -> Any:
    if not operation.tokens:
        if operation.op == "remove":
            raise PatchApplyError("cannot remove the whole document")
        if operation.op == "test":
            _check_equal(document, operation.value)
            return document
        return _copy_json(operation.value, "value")
    parent = _resolve(document, operation.tokens[:-1])
    token = operation.tokens[-1]
    if isinstance(parent, dict):
        _apply_to_object(parent, token, operation)
    elif isinstance(parent, list):
        _apply_to_array(parent, token, operation)
    else:
        raise PatchApplyError(f"parent of target is a {_kind(parent)}, not an object or array")
    return document


def _apply_to_object(parent: dict[str, Any], key: str, operation: PatchOperation) -> None:
    if operation.op == "add":
        parent[key] = _copy_json(operation.value, "value")
        return
    if key not in parent:
        raise PatchApplyError(f"member {key!r} does not exist")
    if operation.op == "remove":
        del parent[key]
    elif operation.op == "replace":
        parent[key] = _copy_json(operation.value, "value")
    else:
        _check_equal(parent[key], operation.value)


def _apply_to_array(parent: list[Any], token: str, operation: PatchOperation) -> None:
    if operation.op == "add" and token == _APPEND_TOKEN:
        parent.append(_copy_json(operation.value, "value"))
        return
    index = _array_index(token)
    limit = len(parent) if operation.op == "add" else len(parent) - 1
    if index > limit:
        raise PatchApplyError(f"array index {index} is out of range for length {len(parent)}")
    if operation.op == "add":
        parent.insert(index, _copy_json(operation.value, "value"))
    elif operation.op == "remove":
        del parent[index]
    elif operation.op == "replace":
        parent[index] = _copy_json(operation.value, "value")
    else:
        _check_equal(parent[index], operation.value)


def _resolve(document: Any, tokens: Sequence[str]) -> Any:
    current = document
    for token in tokens:
        if isinstance(current, dict):
            if token not in current:
                raise PatchApplyError(f"member {token!r} does not exist")
            current = current[token]
        elif isinstance(current, list):
            index = _array_index(token)
            if index >= len(current):
                raise PatchApplyError(f"array index {index} is out of range for length {len(current)}")
            current = current[index]
        else:
            raise PatchApplyError(f"cannot descend into a {_kind(current)} with token {token!r}")
    return current


def _array_index(token: str) -> int:
    if not _ARRAY_INDEX_RE.fullmatch(token):
        raise PatchApplyError(f"invalid array index {token!r}")
    return int(token)


def _check_equal(actual: Any, expected: Any) -> None:
    if not _json_equal(actual, expected):
        raise PatchTestError(f"expected {expected!r}, found {actual!r}")


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values, keeping booleans distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    return type(left) is type(right) and left == right


def _copy_json(value: Any, label: str, _active: frozenset[int] = frozenset()) -> Any:
    """Deep-copy ``value``, rejecting anything that is not plain JSON data."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise InvalidPatchError(f"{label} contains a non-finite number: {value!r}")
        return value
    if isinstance(value, (dict, list)):
        if id(value) in _active:
            raise InvalidPatchError(f"{label} contains a reference cycle")
        active = _active | {id(value)}
        if isinstance(value, list):
            return [_copy_json(item, label, active) for item in value]
        copied = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise InvalidPatchError(f"{label} has a non-string object key: {key!r}")
            copied[key] = _copy_json(item, label, active)
        return copied
    raise InvalidPatchError(f"{label} contains a non-JSON value of type {type(value).__name__}")


def _kind(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    return "string"
