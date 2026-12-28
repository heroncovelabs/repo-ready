"""Apply a subset of RFC 6902 JSON Patch (variant d28f-123).

Supported operations are ``add``, ``remove``, ``replace`` and ``test``;
``move`` and ``copy`` are rejected.  Paths are RFC 6901 JSON Pointers:
``""`` addresses the whole document, every other pointer starts with ``/``
and uses ``~0`` for ``~`` and ``~1`` for ``/`` inside a reference token.

Validation is strict:

* A patch is a list (or tuple) of operation objects; each must be a mapping
  with a string ``op`` and ``path``, plus ``value`` for ``add``, ``replace``
  and ``test``.  Other members are ignored, as RFC 6902 requires.
* Documents and values must be JSON data: ``None``, ``bool``, ``int``,
  finite ``float``, ``str``, lists and dicts with string keys.
* Array indices are decimal without leading zeros; ``-`` (append) is only
  valid as the last token of an ``add``.
* Removing the whole document is rejected.

``test`` compares with JSON semantics: ``1`` equals ``1.0`` but ``True``
never equals ``1``, and object member order is irrelevant.

Application is atomic: the patch runs against a deep copy, so on any error
the input document is left untouched and no partial result escapes.  The
input is never mutated, even on success.  Only the standard library is used.
"""

import copy
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "SUPPORTED_OPS",
    "JsonPatchError",
    "PatchOperation",
    "apply_patch",
    "parse_patch",
    "parse_pointer",
]

SUPPORTED_OPS = ("add", "remove", "replace", "test")

_VALUE_OPS = frozenset({"add", "replace", "test"})


class JsonPatchError(ValueError):
    """Raised for a malformed patch or an operation that cannot be applied.

    ``index`` is the position of the offending operation in the patch, or
    ``None`` when the error is not tied to a single operation.
    """

    def __init__(self, message: str, index: int | None = None) -> None:
        super().__init__(message if index is None else f"operation {index}: {message}")
        self.index = index


class _Missing:
    """Sentinel type for an operation without a ``value`` member."""

    def __repr__(self) -> str:
        return "MISSING"


_MISSING: Any = _Missing()


@dataclass(frozen=True)
class PatchOperation:
    """One validated patch operation."""

    op: str
    path: str
    value: Any = _MISSING

    def __post_init__(self) -> None:
        if not isinstance(self.op, str):
            raise JsonPatchError(f"op must be a string, got {type(self.op).__name__}")
        if self.op not in SUPPORTED_OPS:
            raise JsonPatchError(f"unsupported op {self.op!r}; expected one of {', '.join(SUPPORTED_OPS)}")
        parse_pointer(self.path)
        if self.op in _VALUE_OPS:
            if self.value is _MISSING:
                raise JsonPatchError(f"{self.op} requires a value")
            _check_json(self.value, "value")
        elif self.value is not _MISSING:
            raise JsonPatchError(f"{self.op} does not take a value")

    @property
    def tokens(self) -> tuple[str, ...]:
        """The decoded reference tokens of :attr:`path`."""
        return parse_pointer(self.path)


def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Split an RFC 6901 JSON Pointer into its decoded reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"path must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise JsonPatchError(f"path {pointer!r} must be empty or start with '/'")
    tokens = []
    for raw in pointer[1:].split("/"):
        if "~" in raw.replace("~0", "").replace("~1", ""):
            raise JsonPatchError(f"path {pointer!r} has an invalid '~' escape")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tuple(tokens)


def _check_json(value: Any, where: str) -> None:
    """Raise :class:`JsonPatchError` unless ``value`` is plain JSON data."""
    stack = [(value, where)]
    while stack:
        item, location = stack.pop()
        if item is None or isinstance(item, (bool, int, str)):
            continue
        if isinstance(item, float):
            if not math.isfinite(item):
                raise JsonPatchError(f"{location} holds a non-finite number")
        elif isinstance(item, list):
            stack.extend((child, f"{location}[{i}]") for i, child in enumerate(item))
        elif isinstance(item, dict):
            for key, child in item.items():
                if not isinstance(key, str):
                    raise JsonPatchError(f"{location} has a non-string key {key!r}")
                stack.append((child, f"{location}[{key!r}]"))
        else:
            raise JsonPatchError(f"{location} holds a non-JSON {type(item).__name__}")


def parse_patch(patch: Sequence[Mapping[str, Any] | PatchOperation]) -> tuple[PatchOperation, ...]:
    """Validate a JSON Patch document and return its operations in order.

    Items may be raw operation mappings or ready :class:`PatchOperation`
    instances, which are passed through unchanged.
    """
    if not isinstance(patch, (list, tuple)):
        raise JsonPatchError(f"patch must be a list of operations, got {type(patch).__name__}")
    operations = []
    for index, raw in enumerate(patch):
        if isinstance(raw, PatchOperation):
            operations.append(raw)
            continue
        if not isinstance(raw, Mapping):
            raise JsonPatchError(f"must be an object, got {type(raw).__name__}", index)
        for member in ("op", "path"):
            if member not in raw:
                raise JsonPatchError(f"missing required member {member!r}", index)
        try:
            operations.append(PatchOperation(raw["op"], raw["path"], raw.get("value", _MISSING)))
        except JsonPatchError as exc:
            raise JsonPatchError(str(exc), index) from None
    return tuple(operations)


def _array_index(token: str, length: int, *, allow_end: bool) -> int:
    """Resolve an array reference token; ``allow_end`` permits ``length``."""
    if token == "-" and allow_end:
        return length
    if not token.isdigit() or not token.isascii() or (len(token) > 1 and token[0] == "0"):
        raise JsonPatchError(f"invalid array index {token!r}")
    index = int(token)
    limit = length if allow_end else length - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range for length {length}")
    return index


def _resolve(document: Any, tokens: tuple[str, ...]) -> Any:
    """Return the value addressed by ``tokens``."""
    current = document
    for token in tokens:
        if isinstance(current, dict):
            if token not in current:
                raise JsonPatchError(f"member {token!r} not found")
            current = current[token]
        elif isinstance(current, list):
            current = current[_array_index(token, len(current), allow_end=False)]
        else:
            raise JsonPatchError(f"cannot descend into {type(current).__name__} at {token!r}")
    return current


def _json_equal(left: Any, right: Any) -> bool:
    """Compare two JSON values with RFC 6902 ``test`` semantics."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    return type(left) is type(right) and left == right


def _apply_one(document: Any, operation: PatchOperation) -> Any:
    """Apply ``operation`` in place where possible and return the new root."""
    tokens = operation.tokens
    if operation.op == "test":
        if not _json_equal(_resolve(document, tokens), operation.value):
            raise JsonPatchError(f"test failed at {operation.path!r}")
        return document
    if not tokens:
        if operation.op == "remove":
            raise JsonPatchError("cannot remove the whole document")
        return copy.deepcopy(operation.value)

    parent = _resolve(document, tokens[:-1])
    last = tokens[-1]
    value = copy.deepcopy(operation.value)
    if isinstance(parent, dict):
        if operation.op != "add" and last not in parent:
            raise JsonPatchError(f"member {last!r} not found")
        if operation.op == "remove":
            del parent[last]
        else:
            parent[last] = value
    elif isinstance(parent, list):
        index = _array_index(last, len(parent), allow_end=operation.op == "add")
        if operation.op == "add":
            parent.insert(index, value)
        elif operation.op == "remove":
            del parent[index]
        else:
            parent[index] = value
    else:
        raise JsonPatchError(f"cannot {operation.op} inside {type(parent).__name__}")
    return document


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any] | PatchOperation]) -> Any:
    """Apply ``patch`` to ``document`` atomically and return the result.

    ``patch`` may mix raw operation mappings and :class:`PatchOperation`
    instances.  The whole patch is validated before anything is applied, and
    operations run against a deep copy, so a failure leaves ``document``
    exactly as it was.  Raises :class:`JsonPatchError` on any problem.
    """
    _check_json(document, "document")
    operations = parse_patch(patch)
    working = copy.deepcopy(document)
    for index, operation in enumerate(operations):
        try:
            working = _apply_one(working, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(str(exc), index) from None
    return working
