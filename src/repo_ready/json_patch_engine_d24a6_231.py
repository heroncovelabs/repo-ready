"""Apply RFC 6902 JSON Patch documents with atomic rollback.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON-compatible value made
of dicts, lists and scalars.  Paths are RFC 6901 JSON Pointers: ``""`` is the
whole document, every other pointer starts with ``/`` and its reference
tokens unescape ``~1`` to ``/`` and ``~0`` to ``~``.

The patch is atomic.  Operations run against a private deep copy of the
document, so the caller's input is never mutated; if any operation fails the
working copy is discarded and :class:`JsonPatchError` is raised, leaving the
caller with the untouched original.

Array indices must be ``0`` or a decimal without leading zeros.  ``-`` (the
position after the last element) is accepted only as the target of ``add``.
Parents must already exist, and ``move`` refuses to relocate a value into one
of its own descendants.  ``test`` compares by JSON semantics, so ``true`` does
not equal ``1``.

Only the Python standard library is used.
"""

import copy
import re
from typing import Any

_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")


class JsonPatchError(ValueError):
    """Raised when a patch or pointer is invalid or cannot be applied."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 JSON Pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    tokens = []
    for raw in pointer[1:].split("/"):
        if re.search(r"~(?![01])", raw):
            raise JsonPatchError(f"pointer {pointer!r} has an invalid '~' escape")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` refers to inside ``document``.

    The returned value is a reference into ``document``; it is not copied.
    """
    value = document
    for token in parse_pointer(pointer):
        value = _child(value, token, pointer)
    return value


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Return the result of applying ``patch`` to a copy of ``document``.

    Either every operation succeeds or :class:`JsonPatchError` is raised and
    no change is visible: ``document`` itself is never modified.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            working = _apply_operation(working, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index} failed: {exc}") from exc
    return working


def _apply_operation(document: Any, operation: Any) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    if op not in _OPERATIONS:
        raise JsonPatchError(f"unknown op {op!r}")
    path = _member(operation, "path")
    tokens = parse_pointer(path)

    if op == "add":
        return _add(document, tokens, copy.deepcopy(_member(operation, "value")), path)
    if op == "remove":
        if not tokens:
            raise JsonPatchError("cannot remove the whole document")
        _remove(document, tokens, path)
        return document
    if op == "replace":
        value = copy.deepcopy(_member(operation, "value"))
        if not tokens:
            return value
        _remove(document, tokens, path)
        return _add(document, tokens, value, path)
    if op == "test":
        expected = _member(operation, "value")
        if not _json_equal(resolve_pointer(document, path), expected):
            raise JsonPatchError(f"test failed at {path!r}")
        return document

    source = _member(operation, "from")
    source_tokens = parse_pointer(source)
    if op == "copy":
        value = copy.deepcopy(resolve_pointer(document, source))
        return _add(document, tokens, value, path)
    # move
    if source_tokens == tokens:
        resolve_pointer(document, source)
        return document
    if tokens[: len(source_tokens)] == source_tokens:
        raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
    value = _remove(document, source_tokens, source)
    return _add(document, tokens, value, path)


def _member(operation: dict[str, Any], name: str) -> Any:
    if name not in operation:
        raise JsonPatchError(f"{operation.get('op')!r} operation requires {name!r}")
    return operation[name]


def _child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"pointer {pointer!r}: member {token!r} not found")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(container, token, pointer, allow_end=False)]
    raise JsonPatchError(f"pointer {pointer!r}: cannot traverse into a scalar")


def _array_index(array: list[Any], token: str, pointer: str, allow_end: bool) -> int:
    if token == "-" and allow_end:
        return len(array)
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPatchError(f"pointer {pointer!r}: invalid array index {token!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPatchError(f"pointer {pointer!r}: array index {index} out of range")
    return index


def _parent(document: Any, tokens: list[str], pointer: str) -> Any:
    parent = document
    for token in tokens[:-1]:
        parent = _child(parent, token, pointer)
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError(f"pointer {pointer!r}: parent is not a container")
    return parent


def _add(document: Any, tokens: list[str], value: Any, pointer: str) -> Any:
    if not tokens:
        return value
    parent = _parent(document, tokens, pointer)
    if isinstance(parent, dict):
        parent[tokens[-1]] = value
    else:
        parent.insert(_array_index(parent, tokens[-1], pointer, allow_end=True), value)
    return document


def _remove(document: Any, tokens: list[str], pointer: str) -> Any:
    parent = _parent(document, tokens, pointer)
    if isinstance(parent, dict):
        if tokens[-1] not in parent:
            raise JsonPatchError(f"pointer {pointer!r}: member {tokens[-1]!r} not found")
        return parent.pop(tokens[-1])
    return parent.pop(_array_index(parent, tokens[-1], pointer, allow_end=False))


def _json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right)
        )
    return type(left) is type(right) and left == right
