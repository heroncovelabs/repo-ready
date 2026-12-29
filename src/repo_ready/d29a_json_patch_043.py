"""RFC 6902 JSON Patch subset (variant d29a-043).

Supported operations: ``add``, ``remove``, ``replace`` and ``test``.
Paths are RFC 6901 JSON Pointers.

``apply_patch`` never mutates its input. The patch is applied to a private
copy of the document; if any operation fails, the error is raised and the
caller's document is left untouched (atomic rollback).

Only the standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Union

__all__ = [
    "JsonPatchError",
    "InvalidPatchError",
    "PatchOperationError",
    "PatchOperation",
    "MISSING",
    "SUPPORTED_OPERATIONS",
    "MAX_DEPTH",
    "validate_json_value",
    "parse_pointer",
    "parse_patch",
    "apply_patch",
]

JSON = Union[None, bool, int, float, str, list, dict]

SUPPORTED_OPERATIONS: Final[tuple[str, ...]] = ("add", "remove", "replace", "test")
MAX_DEPTH: Final[int] = 512


class _Missing:
    """Sentinel meaning 'no value given' (distinct from JSON null)."""

    _instance: _Missing | None = None

    def __new__(cls) -> _Missing:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "MISSING"

    def __reduce__(self) -> str:
        return "MISSING"


MISSING: Final[Any] = _Missing()


class JsonPatchError(Exception):
    """Base class for all JSON Patch errors."""


class InvalidPatchError(JsonPatchError, ValueError):
    """A patch, operation, pointer or JSON value is malformed."""


class PatchOperationError(JsonPatchError):
    """A well-formed operation could not be applied to the document."""


@dataclass(frozen=True)
class PatchOperation:
    """One validated patch operation.

    ``value`` is ``MISSING`` for ``remove``; it is required for the other ops.
    """

    op: str
    path: str
    value: Any = MISSING

    def __post_init__(self) -> None:
        if type(self.op) is not str or self.op not in SUPPORTED_OPERATIONS:
            raise InvalidPatchError(f"unsupported op: {self.op!r}")
        if type(self.path) is not str:
            raise InvalidPatchError("path must be a string")
        parse_pointer(self.path)
        if self.op == "remove":
            if self.value is not MISSING:
                raise InvalidPatchError("remove must not have a value")
        else:
            if self.value is MISSING:
                raise InvalidPatchError(f"{self.op} requires a value")
            validate_json_value(self.value)


def validate_json_value(value: Any) -> None:
    """Raise InvalidPatchError unless ``value`` is a plain JSON value.

    Accepted: None, bool, int (any size), finite float, str, list, and dict
    with str keys. Tuples, sets, NaN/infinity and other types are rejected.
    """
    stack: list[tuple[Any, int]] = [(value, 0)]
    while stack:
        current, depth = stack.pop()
        if depth > MAX_DEPTH:
            raise InvalidPatchError(f"JSON value nested deeper than {MAX_DEPTH}")
        if current is None or type(current) in (bool, int, str):
            continue
        if type(current) is float:
            if not math.isfinite(current):
                raise InvalidPatchError("non-finite float is not valid JSON")
            continue
        if type(current) is list:
            stack.extend((item, depth + 1) for item in current)
            continue
        if type(current) is dict:
            for key, item in current.items():
                if type(key) is not str:
                    raise InvalidPatchError("JSON object keys must be strings")
                stack.append((item, depth + 1))
            continue
        raise InvalidPatchError(f"unsupported JSON value type: {type(current).__name__}")


def _copy_json(value: JSON) -> JSON:
    """Deep-copy a value already validated by validate_json_value."""
    if type(value) is list:
        return [_copy_json(item) for item in value]
    if type(value) is dict:
        return {key: _copy_json(item) for key, item in value.items()}
    return value


def _json_equal(a: Any, b: Any) -> bool:
    """JSON equality: booleans never equal numbers; containers compare deeply."""
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a == b
    if a is None or b is None:
        return a is None and b is None
    if type(a) is str or type(b) is str:
        return type(a) is type(b) and a == b
    if type(a) in (int, float) and type(b) in (int, float):
        return a == b
    if type(a) is list and type(b) is list:
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    if type(a) is dict and type(b) is dict:
        if a.keys() != b.keys():
            return False
        return all(_json_equal(a[k], b[k]) for k in a)
    return False


def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Split an RFC 6901 JSON Pointer into unescaped reference tokens."""
    if type(pointer) is not str:
        raise InvalidPatchError("pointer must be a string")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise InvalidPatchError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens: list[str] = []
    for raw in pointer[1:].split("/"):
        token_chars: list[str] = []
        i = 0
        while i < len(raw):
            ch = raw[i]
            if ch == "~":
                if i + 1 >= len(raw) or raw[i + 1] not in ("0", "1"):
                    raise InvalidPatchError(f"invalid escape in pointer: {pointer!r}")
                token_chars.append("~" if raw[i + 1] == "0" else "/")
                i += 2
            else:
                token_chars.append(ch)
                i += 1
        tokens.append("".join(token_chars))
    return tuple(tokens)


def _is_index(token: str) -> bool:
    if token == "0":
        return True
    return bool(token) and token[0] in "123456789" and token.isascii() and token.isdigit()


def _resolve_parent(doc: JSON, tokens: tuple[str, ...], path: str) -> tuple[Any, str]:
    """Return (container, last_token) for a non-empty token tuple."""
    node: Any = doc
    for token in tokens[:-1]:
        node = _step(node, token, path)
    return node, tokens[-1]


def _step(node: Any, token: str, path: str) -> Any:
    if type(node) is dict:
        if token not in node:
            raise PatchOperationError(f"path not found: {path!r}")
        return node[token]
    if type(node) is list:
        if not _is_index(token) or int(token) >= len(node):
            raise PatchOperationError(f"path not found: {path!r}")
        return node[int(token)]
    raise PatchOperationError(f"path not found: {path!r}")


def _get(doc: JSON, tokens: tuple[str, ...], path: str) -> Any:
    node: Any = doc
    for token in tokens:
        node = _step(node, token, path)
    return node


def _add(doc: JSON, path: str, value: JSON) -> JSON:
    tokens = parse_pointer(path)
    if not tokens:
        return _copy_json(value)
    parent, key = _resolve_parent(doc, tokens, path)
    if type(parent) is dict:
        parent[key] = value
    elif type(parent) is list:
        if key == "-":
            parent.append(value)
        elif _is_index(key) and int(key) <= len(parent):
            parent.insert(int(key), value)
        else:
            raise PatchOperationError(f"invalid array index for add: {path!r}")
    else:
        raise PatchOperationError(f"path not found: {path!r}")
    return doc


def _remove(doc: JSON, path: str) -> JSON:
    tokens = parse_pointer(path)
    if not tokens:
        raise PatchOperationError("cannot remove the document root")
    parent, key = _resolve_parent(doc, tokens, path)
    if type(parent) is dict and key in parent:
        del parent[key]
    elif type(parent) is list and _is_index(key) and int(key) < len(parent):
        del parent[int(key)]
    else:
        raise PatchOperationError(f"path not found: {path!r}")
    return doc


def _replace(doc: JSON, path: str, value: JSON) -> JSON:
    tokens = parse_pointer(path)
    if not tokens:
        return _copy_json(value)
    _get(doc, tokens, path)  # raises if the target does not exist
    parent, key = _resolve_parent(doc, tokens, path)
    if type(parent) is dict:
        parent[key] = value
    else:
        parent[int(key)] = value
    return doc


def _test(doc: JSON, path: str, value: JSON) -> JSON:
    target = _get(doc, parse_pointer(path), path)
    if not _json_equal(target, value):
        raise PatchOperationError(f"test failed at {path!r}")
    return doc


def parse_patch(patch: Any) -> tuple[PatchOperation, ...]:
    """Validate a JSON Patch array and return its operations in order.

    Each element must be a mapping with exactly the members ``op`` and
    ``path`` plus ``value`` where the operation requires it. Elements that are
    already PatchOperation instances are accepted as-is.
    """
    if type(patch) not in (list, tuple):
        raise InvalidPatchError("patch must be a list of operations")
    ops: list[PatchOperation] = []
    for index, record in enumerate(patch):
        if isinstance(record, PatchOperation):
            ops.append(record)
            continue
        if not isinstance(record, Mapping):
            raise InvalidPatchError(f"operation {index} must be an object")
        for key in record:
            if type(key) is not str:
                raise InvalidPatchError(f"operation {index} has a non-string member name")
        if "op" not in record or "path" not in record:
            raise InvalidPatchError(f"operation {index} requires 'op' and 'path'")
        allowed = {"op", "path"} | ({"value"} if record["op"] != "remove" else set())
        unknown = set(record) - allowed
        if unknown:
            raise InvalidPatchError(
                f"operation {index} has unexpected members: {sorted(unknown)}"
            )
        try:
            ops.append(
                PatchOperation(
                    op=record["op"],
                    path=record["path"],
                    value=record["value"] if "value" in record else MISSING,
                )
            )
        except InvalidPatchError as exc:
            raise InvalidPatchError(f"operation {index}: {exc}") from exc
    return tuple(ops)


def apply_patch(document: Any, patch: Any) -> JSON:
    """Apply a JSON Patch to ``document`` and return the new document.

    The input document and patch are not modified. If any operation fails the
    exception propagates and no partial result is returned.

    Raises:
        InvalidPatchError: the document, patch, or a pointer/value is malformed.
        PatchOperationError: an operation cannot be applied (missing path,
            failed test, bad index, removing the root).
    """
    validate_json_value(document)
    ops = parse_patch(patch)
    working = _copy_json(document)
    for index, operation in enumerate(ops):
        try:
            if operation.op == "remove":
                working = _remove(working, operation.path)
                continue
            value = _copy_json(operation.value)
            if operation.op == "add":
                working = _add(working, operation.path, value)
            elif operation.op == "replace":
                working = _replace(working, operation.path, value)
            else:
                working = _test(working, operation.path, value)
        except PatchOperationError as exc:
            raise PatchOperationError(f"operation {index} ({operation.op}): {exc}") from exc
    return working
