"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a sequence of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON document and returns
the patched result.  The caller's document and patch are never mutated: every
operation runs against a private deep copy, and if any operation fails the
copy is discarded and :class:`JsonPatchError` is raised, so a patch is applied
either completely or not at all.

:func:`parse_pointer` and :func:`resolve_pointer` expose the RFC 6901 layer:
``~1`` unescapes to ``/`` and ``~0`` to ``~``, array indices must be ``0`` or
a decimal without leading zeros, and ``-`` (past the end) is only accepted as
an ``add`` target.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import Any

_END_OF_ARRAY = "-"
_VALUE_OPS = frozenset({"add", "replace", "test"})
_FROM_OPS = frozenset({"move", "copy"})
_ALL_OPS = _VALUE_OPS | _FROM_OPS | {"remove"}


class JsonPointerError(ValueError):
    """Raised for malformed or unresolvable JSON Pointers."""


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or one of its operations fails."""


def parse_pointer(pointer: str) -> list[str]:
    """Split ``pointer`` into unescaped reference tokens (``""`` is the root)."""
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    return [_unescape(token, pointer) for token in pointer[1:].split("/")]


def _unescape(token: str, pointer: str) -> str:
    index = token.find("~")
    while index != -1:
        if token[index + 1 : index + 2] not in ("0", "1"):
            raise JsonPointerError(f"invalid escape sequence in pointer {pointer!r}")
        index = token.find("~", index + 2)
    # ~1 must be decoded before ~0 so that "~01" becomes "~1", not "/".
    return token.replace("~1", "/").replace("~0", "~")


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` refers to inside ``document``."""
    current = document
    for token in parse_pointer(pointer):
        current = _child(current, token, pointer)
    return current


def _child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member {token!r} not found for pointer {pointer!r}")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(container, token, pointer, allow_end=False)]
    raise JsonPointerError(f"cannot traverse into a scalar at {pointer!r}")


def _array_index(array: list[Any], token: str, pointer: str, *, allow_end: bool) -> int:
    if token == _END_OF_ARRAY:
        if allow_end:
            return len(array)
        raise JsonPointerError(f"'-' does not refer to an existing element in {pointer!r}")
    if not token.isdigit() or not token.isascii() or (len(token) > 1 and token[0] == "0"):
        raise JsonPointerError(f"invalid array index {token!r} in {pointer!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPointerError(f"array index {index} out of range in {pointer!r}")
    return index


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any]]) -> Any:
    """Apply ``patch`` atomically and return the patched copy of ``document``."""
    if isinstance(patch, (str, bytes)) or not isinstance(patch, Sequence):
        raise JsonPatchError("patch must be a sequence of operation objects")
    working = copy.deepcopy(document)
    for position, operation in enumerate(patch):
        try:
            working = _apply_operation(working, operation)
        except (JsonPointerError, JsonPatchError) as exc:
            # The working copy is discarded, rolling back earlier operations.
            raise JsonPatchError(f"operation {position} failed: {exc}") from exc
    return working


def _apply_operation(document: Any, operation: Mapping[str, Any]) -> Any:
    if not isinstance(operation, Mapping):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    if op not in _ALL_OPS:
        raise JsonPatchError(f"unknown op {op!r}")
    path = _required(operation, "path")
    if not isinstance(path, str):
        raise JsonPatchError("'path' must be a string")
    tokens = parse_pointer(path)

    if op == "add":
        return _add(document, tokens, path, copy.deepcopy(_required(operation, "value")))
    if op == "remove":
        _remove(document, tokens, path)
        return document
    if op == "replace":
        value = copy.deepcopy(_required(operation, "value"))
        if tokens:
            _remove(document, tokens, path)
        return _add(document, tokens, path, value)
    if op == "test":
        if not _json_equal(resolve_pointer(document, path), _required(operation, "value")):
            raise JsonPatchError(f"test failed at {path!r}")
        return document

    source = _required(operation, "from")
    if not isinstance(source, str):
        raise JsonPatchError("'from' must be a string")
    source_tokens = parse_pointer(source)
    if op == "copy":
        return _add(document, tokens, path, copy.deepcopy(resolve_pointer(document, source)))
    if tokens == source_tokens:
        resolve_pointer(document, source)
        return document
    if tokens[: len(source_tokens)] == source_tokens:
        raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
    return _add(document, tokens, path, _remove(document, source_tokens, source))


def _required(operation: Mapping[str, Any], member: str) -> Any:
    if member not in operation:
        raise JsonPatchError(f"op {operation.get('op')!r} requires {member!r}")
    return operation[member]


def _parent(document: Any, tokens: list[str], pointer: str) -> Any:
    parent = document
    for token in tokens[:-1]:
        parent = _child(parent, token, pointer)
    return parent


def _add(document: Any, tokens: list[str], pointer: str, value: Any) -> Any:
    if not tokens:
        return value
    parent = _parent(document, tokens, pointer)
    key = tokens[-1]
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(parent, key, pointer, allow_end=True), value)
    else:
        raise JsonPointerError(f"parent of {pointer!r} is not a container")
    return document


def _remove(document: Any, tokens: list[str], pointer: str) -> Any:
    """Remove the target of ``tokens`` in place and return the removed value."""
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _parent(document, tokens, pointer)
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPointerError(f"member {key!r} not found for pointer {pointer!r}")
        return parent.pop(key)
    if isinstance(parent, list):
        return parent.pop(_array_index(parent, key, pointer, allow_end=False))
    raise JsonPointerError(f"parent of {pointer!r} is not a container")


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values, treating booleans and numbers as distinct types."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    return left == right
