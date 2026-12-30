"""RFC 6902 JSON Patch subset (variant d30a-063): ``add``, ``remove``, ``replace``, ``test``.

A patch is a list of operation objects applied in order to a JSON document
made of ``dict`` (string keys), ``list``, ``str``, ``int``, finite ``float``,
``bool`` and ``None``.  Paths are RFC 6901 JSON Pointers.

Application is atomic: operations run against a deep copy of the document,
so when any operation fails the caller's document is left untouched and a
:class:`JsonPatchError` names the index of the failing operation.  Values
taken from the patch are copied too, so the result never aliases the patch.

Validation is strict: ``move``/``copy`` and unknown members are rejected,
array indices must be canonical decimal (no sign, no leading zeros), and
``~`` escapes other than ``~0``/``~1`` are refused.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

SUPPORTED_OPS: Final = ("add", "remove", "replace", "test")

_VALUE_OPS: Final = frozenset({"add", "replace", "test"})
_TOKEN_RE: Final = re.compile(r"(?:[^~]|~[01])*")
_INDEX_RE: Final = re.compile(r"0|[1-9][0-9]*")
_APPEND_TOKEN: Final = "-"


class JsonPatchError(ValueError):
    """Raised when a patch, pointer or document is invalid or cannot be applied."""


class _Missing:
    """Marker type for an operation without a ``value`` member."""

    _instance: _Missing | None = None

    def __new__(cls) -> _Missing:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "MISSING"


MISSING: Final = _Missing()


@dataclass(frozen=True)
class PatchOperation:
    """One validated patch operation.

    ``value`` is :data:`MISSING` for ``remove`` and required for the others.
    """

    op: str
    path: str
    value: Any = MISSING

    def __post_init__(self) -> None:
        if not isinstance(self.op, str) or self.op not in SUPPORTED_OPS:
            raise JsonPatchError(f"unsupported op; expected one of {', '.join(SUPPORTED_OPS)}")
        parse_pointer(self.path)
        has_value = self.value is not MISSING
        if self.op in _VALUE_OPS and not has_value:
            raise JsonPatchError(f"{self.op!r} operation requires a 'value'")
        if self.op == "remove" and has_value:
            raise JsonPatchError("'remove' operation must not have a 'value'")
        if has_value:
            _validate_json(self.value, "value")

    @property
    def tokens(self) -> tuple[str, ...]:
        """Return the decoded reference tokens of :attr:`path`."""
        return parse_pointer(self.path)

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> PatchOperation:
        """Build an operation from a JSON object such as ``{"op": "add", ...}``."""
        if not isinstance(raw, Mapping):
            raise JsonPatchError("operation must be an object")
        unknown = sorted(str(key) for key in raw if key not in ("op", "path", "value"))
        if unknown:
            raise JsonPatchError(f"operation has unsupported members: {', '.join(unknown)}")
        for name in ("op", "path"):
            if name not in raw:
                raise JsonPatchError(f"operation is missing {name!r}")
            if not isinstance(raw[name], str):
                raise JsonPatchError(f"operation {name!r} must be a string")
        return cls(op=raw["op"], path=raw["path"], value=raw.get("value", MISSING))

    def to_dict(self) -> dict[str, Any]:
        """Return the operation as a JSON-compatible object."""
        result: dict[str, Any] = {"op": self.op, "path": self.path}
        if self.value is not MISSING:
            result["value"] = copy.deepcopy(self.value)
        return result


def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Decode an RFC 6901 JSON Pointer into its reference tokens.

    ``""`` is the whole document and yields ``()``.  Any other pointer must
    start with ``/``; ``~1`` decodes to ``/`` and ``~0`` to ``~``.
    """
    if not isinstance(pointer, str):
        raise JsonPatchError("path must be a string")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise JsonPatchError("path must be empty or start with '/'")
    tokens = pointer[1:].split("/")
    for token in tokens:
        if not _TOKEN_RE.fullmatch(token):
            raise JsonPatchError("path has an invalid '~' escape; use '~0' or '~1'")
    return tuple(token.replace("~1", "/").replace("~0", "~") for token in tokens)


def parse_patch(patch: Sequence[Mapping[str, Any] | PatchOperation]) -> tuple[PatchOperation, ...]:
    """Validate ``patch`` and return its operations in order.

    Items may be raw JSON objects or :class:`PatchOperation` instances.  An
    empty patch is valid and yields ``()``.
    """
    if isinstance(patch, (str, bytes, bytearray, Mapping)) or not isinstance(patch, Sequence):
        raise JsonPatchError("patch must be a list of operations")
    operations: list[PatchOperation] = []
    for index, item in enumerate(patch):
        try:
            operations.append(item if isinstance(item, PatchOperation) else PatchOperation.from_mapping(item))
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index}: {exc}") from None
    return tuple(operations)


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any] | PatchOperation]) -> Any:
    """Apply ``patch`` to ``document`` and return the patched copy.

    ``document`` is never modified.  If any operation fails, no partial
    result is returned and :class:`JsonPatchError` reports the first failing
    operation index.
    """
    operations = parse_patch(patch)
    _validate_json(document, "document")
    result = copy.deepcopy(document)
    for index, operation in enumerate(operations):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index} ({operation.op} {operation.path!r}): {exc}") from None
    return result


def _apply_operation(document: Any, operation: PatchOperation) -> Any:
    tokens = operation.tokens
    if not tokens:
        if operation.op == "remove":
            raise JsonPatchError("cannot remove the whole document")
        if operation.op == "test":
            _check_equal(document, operation.value)
            return document
        return copy.deepcopy(operation.value)

    parent = _resolve(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        _apply_to_object(parent, key, operation)
    elif isinstance(parent, list):
        _apply_to_array(parent, key, operation)
    else:
        raise JsonPatchError("parent of target is not an object or array")
    return document


def _apply_to_object(parent: dict[str, Any], key: str, operation: PatchOperation) -> None:
    if operation.op == "add":
        parent[key] = copy.deepcopy(operation.value)
        return
    if key not in parent:
        raise JsonPatchError("target member does not exist")
    if operation.op == "remove":
        del parent[key]
    elif operation.op == "replace":
        parent[key] = copy.deepcopy(operation.value)
    else:
        _check_equal(parent[key], operation.value)


def _apply_to_array(parent: list[Any], token: str, operation: PatchOperation) -> None:
    if operation.op == "add":
        index = len(parent) if token == _APPEND_TOKEN else _array_index(token, len(parent) + 1)
        parent.insert(index, copy.deepcopy(operation.value))
        return
    index = _array_index(token, len(parent))
    if operation.op == "remove":
        del parent[index]
    elif operation.op == "replace":
        parent[index] = copy.deepcopy(operation.value)
    else:
        _check_equal(parent[index], operation.value)


def _resolve(document: Any, tokens: tuple[str, ...]) -> Any:
    current = document
    for token in tokens:
        if isinstance(current, dict):
            if token not in current:
                raise JsonPatchError("path does not exist")
            current = current[token]
        elif isinstance(current, list):
            current = current[_array_index(token, len(current))]
        else:
            raise JsonPatchError("path traverses a scalar value")
    return current


def _array_index(token: str, limit: int) -> int:
    """Return ``token`` as an array index in ``range(limit)``."""
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError("array index must be a non-negative integer without leading zeros")
    index = int(token)
    if index >= limit:
        raise JsonPatchError("array index is out of range")
    return index


def _check_equal(actual: Any, expected: Any) -> None:
    if not json_equal(actual, expected):
        raise JsonPatchError("test failed: value does not match")


def json_equal(left: Any, right: Any) -> bool:
    """Compare two JSON values with JSON semantics.

    Unlike ``==``, booleans never equal numbers (``True != 1``); ints and
    floats compare numerically (``1 == 1.0``).
    """
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left is right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(json_equal(left[key], right[key]) for key in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(json_equal(a, b) for a, b in zip(left, right))
    if type(left) is not type(right):
        return False
    return left == right


def _validate_json(value: Any, label: str, _active: frozenset[int] = frozenset()) -> None:
    """Reject values that are not plain, finite, acyclic JSON."""
    if value is None or isinstance(value, (bool, str, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JsonPatchError(f"{label} contains a non-finite number")
        return
    if not isinstance(value, (dict, list)):
        raise JsonPatchError(f"{label} contains a non-JSON type: {type(value).__name__}")
    if id(value) in _active:
        raise JsonPatchError(f"{label} contains a reference cycle")
    active = _active | {id(value)}
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise JsonPatchError(f"{label} contains a non-string object key")
            _validate_json(item, label, active)
    else:
        for item in value:
            _validate_json(item, label, active)
