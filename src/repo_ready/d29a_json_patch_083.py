"""RFC 6902 JSON Patch subset (variant d29a-083).

Supported operations: ``add``, ``remove``, ``replace`` and ``test``.
Paths are JSON Pointers (RFC 6901). The module is stdlib-only.

Behaviour:

* Inputs are validated before anything is applied. Documents and patch
  values must be strict JSON values (``dict`` with ``str`` keys, ``list``,
  ``str``, ``int``, finite ``float``, ``bool`` or ``None``).
* ``apply_patch`` never mutates its input. Operations run against a deep
  copy, so a failing operation rolls back everything (atomic semantics).
* Errors are raised as :class:`JsonPatchError` subclasses. Malformed patch
  records raise :class:`PatchValidationError`; operations that cannot be
  applied raise :class:`PatchApplyError`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Final, Literal, Sequence

__all__ = [
    "JsonPatchError",
    "PatchValidationError",
    "PatchApplyError",
    "Operation",
    "UNSET",
    "MAX_DEPTH",
    "validate_json_value",
    "parse_pointer",
    "json_equal",
    "parse_patch",
    "apply_patch",
]

OpName = Literal["add", "remove", "replace", "test"]

_VALID_OPS: Final[frozenset[str]] = frozenset({"add", "remove", "replace", "test"})
_OPS_WITH_VALUE: Final[frozenset[str]] = frozenset({"add", "replace", "test"})
MAX_DEPTH: Final[int] = 256


class JsonPatchError(ValueError):
    """Base class for every error raised by this module."""


class PatchValidationError(JsonPatchError):
    """A document, path, or patch record is malformed."""


class PatchApplyError(JsonPatchError):
    """A well-formed operation could not be applied (missing path, failed test)."""


class _Unset:
    """Sentinel type: marks an operation without a ``value`` member."""

    _instance: _Unset | None = None

    def __new__(cls) -> _Unset:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "UNSET"

    def __reduce__(self) -> str:
        return "UNSET"


UNSET: Final[Any] = _Unset()


@dataclass(frozen=True)
class Operation:
    """One validated JSON Patch operation."""

    op: OpName
    path: str
    value: Any = field(default=UNSET)

    def __post_init__(self) -> None:
        if not isinstance(self.op, str) or self.op not in _VALID_OPS:
            raise PatchValidationError(f"unsupported op: {self.op!r}")
        if not isinstance(self.path, str):
            raise PatchValidationError("path must be a string")
        parse_pointer(self.path)
        has_value = self.value is not UNSET
        if self.op in _OPS_WITH_VALUE:
            if not has_value:
                raise PatchValidationError(f"op {self.op!r} requires a value")
            validate_json_value(self.value, "value")
        elif has_value:
            raise PatchValidationError(f"op {self.op!r} must not have a value")


def validate_json_value(value: Any, where: str = "value", _depth: int = 0) -> None:
    """Raise :class:`PatchValidationError` unless *value* is a strict JSON value."""
    if _depth > MAX_DEPTH:
        raise PatchValidationError(f"{where}: nesting deeper than {MAX_DEPTH}")
    if value is None or isinstance(value, (bool, str, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise PatchValidationError(f"{where}: non-finite float")
        return
    if isinstance(value, list):
        for i, item in enumerate(value):
            validate_json_value(item, f"{where}[{i}]", _depth + 1)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise PatchValidationError(f"{where}: object keys must be strings")
            validate_json_value(item, f"{where}.{key}", _depth + 1)
        return
    raise PatchValidationError(f"{where}: not a JSON value ({type(value).__name__})")


def parse_pointer(path: str) -> tuple[str, ...]:
    """Split an RFC 6901 JSON Pointer into unescaped reference tokens."""
    if not isinstance(path, str):
        raise PatchValidationError("path must be a string")
    if path == "":
        return ()
    if not path.startswith("/"):
        raise PatchValidationError(f"path must be empty or start with '/': {path!r}")
    tokens: list[str] = []
    for raw in path[1:].split("/"):
        token = []
        i = 0
        while i < len(raw):
            ch = raw[i]
            if ch == "~":
                nxt = raw[i + 1 : i + 2]
                if nxt == "0":
                    token.append("~")
                elif nxt == "1":
                    token.append("/")
                else:
                    raise PatchValidationError(f"invalid escape in path: {path!r}")
                i += 2
            else:
                token.append(ch)
                i += 1
        tokens.append("".join(token))
    return tuple(tokens)


def json_equal(a: Any, b: Any) -> bool:
    """JSON equality: ``True`` never equals ``1``; objects and arrays compare deeply."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, str) or isinstance(b, str):
        return isinstance(a, str) and isinstance(b, str) and a == b
    if isinstance(a, (int, float)) or isinstance(b, (int, float)):
        if not (isinstance(a, (int, float)) and isinstance(b, (int, float))):
            return False
        return a == b
    if isinstance(a, list) or isinstance(b, list):
        if not (isinstance(a, list) and isinstance(b, list)) or len(a) != len(b):
            return False
        return all(json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return False
        return all(json_equal(a[k], b[k]) for k in a)
    return False


def parse_patch(patch: Sequence[Any]) -> tuple[Operation, ...]:
    """Validate a JSON Patch document (a list of operation objects)."""
    if not isinstance(patch, (list, tuple)):
        raise PatchValidationError("patch must be a list of operations")
    operations: list[Operation] = []
    for index, record in enumerate(patch):
        where = f"patch[{index}]"
        if not isinstance(record, dict):
            raise PatchValidationError(f"{where}: operation must be an object")
        for key in record:
            if not isinstance(key, str):
                raise PatchValidationError(f"{where}: member names must be strings")
        if "op" not in record or "path" not in record:
            raise PatchValidationError(f"{where}: 'op' and 'path' are required")
        op = record["op"]
        if not isinstance(op, str) or op not in _VALID_OPS:
            raise PatchValidationError(f"{where}: unsupported op: {op!r}")
        allowed = {"op", "path"} | ({"value"} if op in _OPS_WITH_VALUE else set())
        unknown = sorted(k for k in record if k not in allowed)
        if unknown:
            raise PatchValidationError(f"{where}: unexpected members for {op!r}: {unknown}")
        path = record["path"]
        if not isinstance(path, str):
            raise PatchValidationError(f"{where}: path must be a string")
        try:
            if op in _OPS_WITH_VALUE:
                if "value" not in record:
                    raise PatchValidationError(f"{where}: op {op!r} requires 'value'")
                operations.append(Operation(op, path, record["value"]))  # type: ignore[arg-type]
            else:
                operations.append(Operation(op, path))  # type: ignore[arg-type]
        except PatchValidationError as exc:
            raise PatchValidationError(f"{where}: {exc}") from None
    return tuple(operations)


def _clone(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _clone(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clone(v) for v in value]
    return value


def _array_index(token: str, container: list[Any], allow_end: bool) -> int:
    if token == "-":
        if allow_end:
            return len(container)
        raise PatchApplyError("'-' index is only valid for add")
    if not token.isascii() or not token.isdigit() or (len(token) > 1 and token[0] == "0"):
        raise PatchApplyError(f"invalid array index: {token!r}")
    index = int(token)
    limit = len(container) if allow_end else len(container) - 1
    if index > limit:
        raise PatchApplyError(f"array index out of range: {index}")
    return index


def _step(container: Any, token: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise PatchApplyError(f"path not found: {token!r}")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(token, container, allow_end=False)]
    raise PatchApplyError(f"cannot descend into scalar at {token!r}")


def _apply_one(doc: Any, operation: Operation) -> Any:
    tokens = parse_pointer(operation.path)
    if not tokens:
        if operation.op == "remove":
            raise PatchApplyError("cannot remove the document root")
        if operation.op == "test":
            if not json_equal(doc, operation.value):
                raise PatchApplyError("test failed at root")
            return doc
        return _clone(operation.value)

    parent = doc
    for token in tokens[:-1]:
        parent = _step(parent, token)
    last = tokens[-1]

    if operation.op == "test":
        target = _step(parent, last)
        if not json_equal(target, operation.value):
            raise PatchApplyError(f"test failed at {operation.path!r}")
        return doc

    if isinstance(parent, dict):
        if operation.op == "add":
            parent[last] = _clone(operation.value)
        elif last not in parent:
            raise PatchApplyError(f"path not found: {operation.path!r}")
        elif operation.op == "remove":
            del parent[last]
        else:
            parent[last] = _clone(operation.value)
    elif isinstance(parent, list):
        if operation.op == "add":
            parent.insert(_array_index(last, parent, allow_end=True), _clone(operation.value))
        else:
            index = _array_index(last, parent, allow_end=False)
            if operation.op == "remove":
                del parent[index]
            else:
                parent[index] = _clone(operation.value)
    else:
        raise PatchApplyError(f"cannot modify scalar at {operation.path!r}")
    return doc


def apply_patch(document: Any, patch: Sequence[Any]) -> Any:
    """Apply a JSON Patch to *document* and return the patched copy.

    The input document and patch are never mutated. If any operation fails the
    whole patch is rolled back: no partial result is returned and the caller's
    document is untouched.
    """
    validate_json_value(document, "document")
    operations = parse_patch(patch)
    working = _clone(document)
    for operation in operations:
        working = _apply_one(working, operation)
    return working
