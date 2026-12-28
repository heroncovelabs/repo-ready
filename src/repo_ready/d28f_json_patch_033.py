"""RFC 6902 JSON Patch subset (variant d28f-033).

Supports the ``add``, ``remove``, ``replace`` and ``test`` operations with
RFC 6901 JSON Pointer paths. Patches are applied atomically: every operation
runs against a private copy of the document, so a failing operation leaves
the caller's document untouched and no partial result is ever returned.

Validation is deliberately strict: documents and values must be plain JSON
(``dict`` with ``str`` keys, ``list``, ``str``, ``int``, finite ``float``,
``bool`` or ``None``), and operation objects may only carry the members their
operation defines.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

SUPPORTED_OPS: tuple[str, ...] = ("add", "remove", "replace", "test")

_ALLOWED_MEMBERS: dict[str, frozenset[str]] = {
    "add": frozenset({"op", "path", "value"}),
    "remove": frozenset({"op", "path"}),
    "replace": frozenset({"op", "path", "value"}),
    "test": frozenset({"op", "path", "value"}),
}

_MISSING: Any = object()


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or cannot be applied."""


class PatchTestFailed(JsonPatchError):
    """Raised when a ``test`` operation does not match the document."""


@dataclass(frozen=True)
class PatchOperation:
    """A single validated patch operation."""

    op: str
    path: str
    value: Any = None

    @property
    def tokens(self) -> tuple[str, ...]:
        return parse_pointer(self.path)


def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Split an RFC 6901 JSON Pointer into its unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        tokens.append(_unescape_token(raw, pointer))
    return tuple(tokens)


def _unescape_token(raw: str, pointer: str) -> str:
    out = []
    index = 0
    while index < len(raw):
        char = raw[index]
        if char == "~":
            nxt = raw[index + 1 : index + 2]
            if nxt == "0":
                out.append("~")
            elif nxt == "1":
                out.append("/")
            else:
                raise JsonPatchError(f"invalid escape in pointer {pointer!r}")
            index += 2
        else:
            out.append(char)
            index += 1
    return "".join(out)


def parse_operation(raw: Mapping[str, Any], position: int = 0) -> PatchOperation:
    """Validate one raw operation object and convert it to a PatchOperation."""
    where = f"operation {position}"
    if not isinstance(raw, Mapping):
        raise JsonPatchError(f"{where}: must be an object, got {type(raw).__name__}")
    op = raw.get("op", _MISSING)
    if op is _MISSING:
        raise JsonPatchError(f"{where}: missing 'op'")
    if not isinstance(op, str) or op not in SUPPORTED_OPS:
        raise JsonPatchError(f"{where}: unsupported op {op!r}")
    unknown = sorted(str(key) for key in raw if key not in _ALLOWED_MEMBERS[op])
    if unknown:
        raise JsonPatchError(f"{where}: unexpected member(s) {', '.join(unknown)}")
    path = raw.get("path", _MISSING)
    if path is _MISSING:
        raise JsonPatchError(f"{where}: missing 'path'")
    if not isinstance(path, str):
        raise JsonPatchError(f"{where}: 'path' must be a string")
    try:
        parse_pointer(path)
    except JsonPatchError as exc:
        raise JsonPatchError(f"{where}: {exc}") from None
    if op == "remove":
        return PatchOperation(op=op, path=path)
    value = raw.get("value", _MISSING)
    if value is _MISSING:
        raise JsonPatchError(f"{where}: missing 'value'")
    try:
        value = _clone_json(value)
    except JsonPatchError as exc:
        raise JsonPatchError(f"{where}: {exc}") from None
    return PatchOperation(op=op, path=path, value=value)


def parse_patch(raw: Sequence[Mapping[str, Any]]) -> tuple[PatchOperation, ...]:
    """Validate a whole patch document (a list of operation objects)."""
    if isinstance(raw, (str, bytes, Mapping)) or not isinstance(raw, Sequence):
        raise JsonPatchError(f"patch must be a list of operations, got {type(raw).__name__}")
    return tuple(parse_operation(item, position) for position, item in enumerate(raw))


def apply_patch(
    document: Any,
    patch: Sequence[Mapping[str, Any] | PatchOperation],
) -> Any:
    """Apply ``patch`` to ``document`` and return the patched copy.

    The input document is never mutated. If any operation fails, a
    JsonPatchError is raised and no changes are visible to the caller.
    """
    if isinstance(patch, (str, bytes, Mapping)) or not isinstance(patch, Sequence):
        raise JsonPatchError(f"patch must be a list of operations, got {type(patch).__name__}")
    operations = tuple(
        item if isinstance(item, PatchOperation) else parse_operation(item, position)
        for position, item in enumerate(patch)
    )
    working = _clone_json(document)
    for position, operation in enumerate(operations):
        try:
            working = _apply_one(working, operation)
        except PatchTestFailed as exc:
            raise PatchTestFailed(f"operation {position}: {exc}") from None
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {position}: {exc}") from None
    return working


def _apply_one(document: Any, operation: PatchOperation) -> Any:
    if operation.op not in SUPPORTED_OPS:
        raise JsonPatchError(f"unsupported op {operation.op!r}")
    tokens = operation.tokens
    if operation.op == "test":
        actual = _resolve(document, tokens, operation.path)
        if not json_equal(actual, operation.value):
            raise PatchTestFailed(f"test failed at {operation.path!r}")
        return document
    if not tokens:
        if operation.op == "remove":
            raise JsonPatchError("cannot remove the document root")
        return _clone_json(operation.value)
    parent = _resolve(document, tokens[:-1], operation.path)
    key = tokens[-1]
    if operation.op == "add":
        _add(parent, key, _clone_json(operation.value), operation.path)
    elif operation.op == "remove":
        _remove(parent, key, operation.path)
    else:
        _replace(parent, key, _clone_json(operation.value), operation.path)
    return document


def _resolve(document: Any, tokens: tuple[str, ...], path: str) -> Any:
    current = document
    for token in tokens:
        if isinstance(current, dict):
            if token not in current:
                raise JsonPatchError(f"path {path!r} not found")
            current = current[token]
        elif isinstance(current, list):
            current = current[_array_index(token, len(current), path, allow_end=False)]
        else:
            raise JsonPatchError(f"path {path!r} traverses a scalar")
    return current


def _array_index(token: str, length: int, path: str, *, allow_end: bool) -> int:
    if token == "-":
        if allow_end:
            return length
        raise JsonPatchError(f"'-' is only valid for add, in {path!r}")
    if not token.isascii() or not token.isdigit() or (len(token) > 1 and token[0] == "0"):
        raise JsonPatchError(f"invalid array index {token!r} in {path!r}")
    index = int(token)
    limit = length if allow_end else length - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range in {path!r}")
    return index


def _add(parent: Any, key: str, value: Any, path: str) -> None:
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(key, len(parent), path, allow_end=True), value)
    else:
        raise JsonPatchError(f"cannot add into a scalar at {path!r}")


def _remove(parent: Any, key: str, path: str) -> None:
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"path {path!r} not found")
        del parent[key]
    elif isinstance(parent, list):
        del parent[_array_index(key, len(parent), path, allow_end=False)]
    else:
        raise JsonPatchError(f"cannot remove from a scalar at {path!r}")


def _replace(parent: Any, key: str, value: Any, path: str) -> None:
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"path {path!r} not found")
        parent[key] = value
    elif isinstance(parent, list):
        parent[_array_index(key, len(parent), path, allow_end=False)] = value
    else:
        raise JsonPatchError(f"cannot replace inside a scalar at {path!r}")


def json_equal(left: Any, right: Any) -> bool:
    """Compare two JSON values, treating booleans as distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            json_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            json_equal(a, b) for a, b in zip(left, right)
        )
    return type(left) is type(right) and left == right


def _clone_json(value: Any) -> Any:
    """Deep-copy ``value``, rejecting anything that is not plain JSON."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JsonPatchError(f"non-finite number {value!r} is not valid JSON")
        return value
    if isinstance(value, list):
        return [_clone_json(item) for item in value]
    if isinstance(value, dict):
        clone = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise JsonPatchError(f"object keys must be strings, got {type(key).__name__}")
            clone[key] = _clone_json(item)
        return clone
    raise JsonPatchError(f"unsupported JSON value of type {type(value).__name__}")
