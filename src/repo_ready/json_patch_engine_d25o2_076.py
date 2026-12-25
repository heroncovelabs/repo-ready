"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a list of patch operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON document and returns
the patched result.  The caller's document is never mutated: operations run
against a private deep copy, so a failure in any operation discards every
change made by earlier ones and leaves the input exactly as it was (atomic
rollback).

Pointers are parsed by :func:`parse_pointer`, which rejects pointers that do
not start with ``/`` and ``~`` escapes other than ``~0`` (``~``) and ``~1``
(``/``).  Array indices must be ``0`` or a decimal number without leading
zeros; ``-`` (the slot past the last element) is only accepted as an ``add``
target.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import Any

_OPERATIONS = frozenset({"add", "remove", "replace", "move", "copy", "test"})
_NEEDS_VALUE = frozenset({"add", "replace", "test"})
_NEEDS_FROM = frozenset({"move", "copy"})
_MISSING = object()


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or cannot be applied."""


class JsonPointerError(JsonPatchError):
    """Raised for malformed pointers or pointers that do not resolve."""


def parse_pointer(pointer: str) -> list[str]:
    """Split a JSON Pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        _check_escapes(raw, pointer)
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def _check_escapes(token: str, pointer: str) -> None:
    index = token.find("~")
    while index != -1:
        if token[index + 1 : index + 2] not in ("0", "1"):
            raise JsonPointerError(f"invalid '~' escape in pointer {pointer!r}")
        index = token.find("~", index + 2)


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` refers to inside ``document``."""
    return _resolve(document, parse_pointer(pointer), pointer)


def _resolve(document: Any, tokens: list[str], pointer: str) -> Any:
    current = document
    for token in tokens:
        if isinstance(current, dict):
            if token not in current:
                raise JsonPointerError(f"member {token!r} not found for {pointer!r}")
            current = current[token]
        elif isinstance(current, list):
            current = current[_array_index(current, token, pointer, allow_end=False)]
        else:
            raise JsonPointerError(f"cannot traverse into a scalar at {pointer!r}")
    return current


def _array_index(array: list, token: str, pointer: str, *, allow_end: bool) -> int:
    """Validate ``token`` as an index into ``array``.

    With ``allow_end`` the index may equal ``len(array)`` (written as the
    number or as ``-``), which is the insertion point used by ``add``.
    """
    if token == "-":
        if allow_end:
            return len(array)
        raise JsonPointerError(f"'-' does not refer to an existing element in {pointer!r}")
    if not token.isascii() or not token.isdigit() or (len(token) > 1 and token[0] == "0"):
        raise JsonPointerError(f"invalid array index {token!r} in {pointer!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPointerError(f"array index {index} out of range in {pointer!r}")
    return index


def _parent(document: Any, tokens: list[str], pointer: str) -> Any:
    parent = _resolve(document, tokens[:-1], pointer)
    if not isinstance(parent, (dict, list)):
        raise JsonPointerError(f"parent of {pointer!r} is not an object or array")
    return parent


def _add(document: Any, tokens: list[str], pointer: str, value: Any) -> Any:
    if not tokens:
        return value
    parent = _parent(document, tokens, pointer)
    if isinstance(parent, dict):
        parent[tokens[-1]] = value
    else:
        parent.insert(_array_index(parent, tokens[-1], pointer, allow_end=True), value)
    return document


def _remove(document: Any, tokens: list[str], pointer: str) -> Any:
    """Detach and return the value at ``tokens``."""
    if not tokens:
        raise JsonPointerError("cannot remove the document root")
    parent = _parent(document, tokens, pointer)
    if isinstance(parent, dict):
        if tokens[-1] not in parent:
            raise JsonPointerError(f"member {tokens[-1]!r} not found for {pointer!r}")
        return parent.pop(tokens[-1])
    return parent.pop(_array_index(parent, tokens[-1], pointer, allow_end=False))


def _replace(document: Any, tokens: list[str], pointer: str, value: Any) -> Any:
    if not tokens:
        return value
    parent = _parent(document, tokens, pointer)
    if isinstance(parent, dict):
        if tokens[-1] not in parent:
            raise JsonPointerError(f"member {tokens[-1]!r} not found for {pointer!r}")
        parent[tokens[-1]] = value
    else:
        parent[_array_index(parent, tokens[-1], pointer, allow_end=False)] = value
    return document


def json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values per RFC 6902 ``test`` semantics.

    Unlike ``==``, booleans never equal numbers (``True`` is not ``1``).
    """
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(json_equal, left, right))
    return type(left) is type(right) and left == right


def _field(operation: Mapping[str, Any], name: str, op: str) -> Any:
    value = operation.get(name, _MISSING)
    if value is _MISSING:
        raise JsonPatchError(f"{op!r} operation requires {name!r}")
    return value


def _apply_one(document: Any, operation: Any) -> Any:
    if not isinstance(operation, Mapping):
        raise JsonPatchError("operation must be an object")
    op = _field(operation, "op", "patch")
    if op not in _OPERATIONS:
        raise JsonPatchError(f"unknown operation {op!r}")
    path = _field(operation, "path", op)
    tokens = parse_pointer(path)
    value = copy.deepcopy(_field(operation, "value", op)) if op in _NEEDS_VALUE else None
    source = _field(operation, "from", op) if op in _NEEDS_FROM else ""
    source_tokens = parse_pointer(source)

    if op == "add":
        return _add(document, tokens, path, value)
    if op == "remove":
        _remove(document, tokens, path)
        return document
    if op == "replace":
        return _replace(document, tokens, path, value)
    if op == "test":
        if not json_equal(_resolve(document, tokens, path), value):
            raise JsonPatchError(f"test failed at {path!r}")
        return document
    if op == "copy":
        return _add(document, tokens, path, copy.deepcopy(_resolve(document, source_tokens, source)))
    # move
    if source_tokens == tokens:
        _resolve(document, source_tokens, source)
        return document
    if tokens[: len(source_tokens)] == source_tokens:
        raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
    moved = _remove(document, source_tokens, source)
    return _add(document, tokens, path, moved)


def apply_patch(document: Any, patch: Sequence[Any]) -> Any:
    """Apply ``patch`` to a copy of ``document`` and return the result.

    Either every operation succeeds or :class:`JsonPatchError` is raised and
    no change is visible; ``document`` itself is never modified.
    """
    if isinstance(patch, (str, bytes)) or not isinstance(patch, Sequence):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for position, operation in enumerate(patch):
        try:
            working = _apply_one(working, operation)
        except JsonPatchError as exc:
            raise type(exc)(f"operation {position}: {exc}") from exc
    return working
