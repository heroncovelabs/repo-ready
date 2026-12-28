"""Apply a subset of RFC 6902 JSON Patch (variant d28f-143).

Pure standard library.  Supported operations are ``add``, ``remove``,
``replace`` and ``test``; paths are RFC 6901 JSON Pointers.

Validation is strict:

- each operation must be a mapping with only the keys ``op``, ``path`` and,
  for ``add``, ``replace`` and ``test``, ``value``;
- documents and values must be JSON data: ``dict`` with ``str`` keys,
  ``list``, ``str``, ``int``, finite ``float``, ``bool`` or ``None``;
- array indices must be ``0`` or digits without a leading zero; ``-``
  (the end of the array) is only accepted by ``add``.

:func:`apply_patch` is atomic: it works on a private deep copy, so the input
document is never mutated and either every operation succeeds or a
:class:`PatchError` is raised and nothing changes.  ``test`` compares by JSON
semantics, so ``True`` does not equal ``1`` and ``1`` equals ``1.0``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "OPERATIONS",
    "PatchError",
    "PatchOperation",
    "apply_patch",
    "parse_patch",
    "parse_pointer",
]

#: Supported operation names, in RFC 6902 order.
OPERATIONS = ("add", "remove", "replace", "test")

_VALUE_OPS = frozenset({"add", "replace", "test"})


class PatchError(ValueError):
    """A malformed patch or an operation that cannot be applied.

    ``index`` is the position of the offending operation, or ``None`` when
    the error is not tied to a single operation.
    """

    def __init__(self, message: str, index: int | None = None) -> None:
        super().__init__(message if index is None else f"operation {index}: {message}")
        self.index = index


@dataclass(frozen=True)
class PatchOperation:
    """One validated operation; ``value`` is ``None`` for ``remove``."""

    op: str
    path: str
    value: Any = None

    @property
    def tokens(self) -> tuple[str, ...]:
        """The unescaped reference tokens of :attr:`path`."""
        return parse_pointer(self.path)


def parse_pointer(path: str) -> tuple[str, ...]:
    """Split an RFC 6901 JSON Pointer into unescaped reference tokens."""
    if not isinstance(path, str):
        raise PatchError(f"path must be a string, got {type(path).__name__}")
    if path == "":
        return ()
    if not path.startswith("/"):
        raise PatchError(f"path must be empty or start with '/': {path!r}")
    tokens = []
    for raw in path[1:].split("/"):
        if "~" in raw.replace("~0", "").replace("~1", ""):
            raise PatchError(f"invalid '~' escape in path: {path!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tuple(tokens)


def parse_patch(operations: Iterable[Mapping[str, Any]]) -> tuple[PatchOperation, ...]:
    """Validate raw operation mappings and return them as :class:`PatchOperation`."""
    if isinstance(operations, (str, bytes, Mapping)) or not isinstance(operations, Iterable):
        raise PatchError("patch must be a sequence of operation mappings")
    return tuple(_parse_operation(raw, index) for index, raw in enumerate(operations))


def apply_patch(document: Any, operations: Iterable[Mapping[str, Any]]) -> Any:
    """Return a patched deep copy of ``document``; the input is never mutated."""
    patch = parse_patch(operations)
    try:
        result = _copy_json(document, "")
    except PatchError as exc:
        raise PatchError(f"document is not JSON data: {exc}") from None
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except PatchError as exc:
            raise PatchError(str(exc), index) from None
    return result


def _parse_operation(raw: Any, index: int) -> PatchOperation:
    if not isinstance(raw, Mapping):
        raise PatchError(f"must be a mapping, got {type(raw).__name__}", index)
    op = raw.get("op")
    if op not in OPERATIONS:
        raise PatchError(f"unsupported op {op!r}; expected one of {', '.join(OPERATIONS)}", index)
    allowed = {"op", "path", "value"} if op in _VALUE_OPS else {"op", "path"}
    unknown = sorted(str(key) for key in raw if key not in allowed)
    if unknown:
        raise PatchError(f"unexpected keys for {op!r}: {', '.join(unknown)}", index)
    if "path" not in raw:
        raise PatchError("missing 'path'", index)
    try:
        tokens = parse_pointer(raw["path"])
    except PatchError as exc:
        raise PatchError(str(exc), index) from None
    if op == "remove" and not tokens:
        raise PatchError("cannot remove the document root", index)
    value = None
    if op in _VALUE_OPS:
        if "value" not in raw:
            raise PatchError(f"missing 'value' for {op!r}", index)
        try:
            value = _copy_json(raw["value"], "")
        except PatchError as exc:
            raise PatchError(f"value is not JSON data: {exc}", index) from None
    return PatchOperation(op=op, path=raw["path"], value=value)


def _copy_json(value: Any, where: str) -> Any:
    """Deep-copy ``value`` while checking that it is JSON data."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise PatchError(f"non-finite number at {where or '/'}")
        return value
    if isinstance(value, list):
        return [_copy_json(item, f"{where}/{i}") for i, item in enumerate(value)]
    if isinstance(value, dict):
        copied = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise PatchError(f"non-string key {key!r} at {where or '/'}")
            copied[key] = _copy_json(item, f"{where}/{key}")
        return copied
    raise PatchError(f"unsupported type {type(value).__name__} at {where or '/'}")


def _apply_operation(document: Any, operation: PatchOperation) -> Any:
    tokens = operation.tokens
    if not tokens:
        if operation.op == "test":
            _check_equal(document, operation)
            return document
        return _copy_json(operation.value, "")
    parent = _resolve(document, tokens[:-1], operation.path)
    last = tokens[-1]
    value = _copy_json(operation.value, "")
    if isinstance(parent, dict):
        if operation.op == "add":
            parent[last] = value
        elif last not in parent:
            raise PatchError(f"path not found: {operation.path!r}")
        elif operation.op == "remove":
            del parent[last]
        elif operation.op == "replace":
            parent[last] = value
        else:
            _check_equal(parent[last], operation)
    elif isinstance(parent, list):
        if operation.op == "add":
            position = len(parent) if last == "-" else _array_index(last, operation.path)
            if position > len(parent):
                raise PatchError(f"index out of range: {operation.path!r}")
            parent.insert(position, value)
        else:
            position = _array_index(last, operation.path)
            if position >= len(parent):
                raise PatchError(f"index out of range: {operation.path!r}")
            if operation.op == "remove":
                del parent[position]
            elif operation.op == "replace":
                parent[position] = value
            else:
                _check_equal(parent[position], operation)
    else:
        raise PatchError(f"parent is not a container: {operation.path!r}")
    return document


def _resolve(document: Any, tokens: tuple[str, ...], path: str) -> Any:
    target = document
    for token in tokens:
        if isinstance(target, dict):
            if token not in target:
                raise PatchError(f"path not found: {path!r}")
            target = target[token]
        elif isinstance(target, list):
            position = _array_index(token, path)
            if position >= len(target):
                raise PatchError(f"index out of range: {path!r}")
            target = target[position]
        else:
            raise PatchError(f"path not found: {path!r}")
    return target


def _array_index(token: str, path: str) -> int:
    if token == "0" or (token.isdigit() and token.isascii() and not token.startswith("0")):
        return int(token)
    raise PatchError(f"invalid array index {token!r} in path {path!r}")


def _check_equal(actual: Any, operation: PatchOperation) -> None:
    if not _json_equal(actual, operation.value):
        raise PatchError(f"test failed at {operation.path!r}")


def _json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    return type(left) is type(right) and left == right
