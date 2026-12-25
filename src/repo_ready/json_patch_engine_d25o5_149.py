"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer paths.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) and returns the patched
document.  The patch is atomic: every operation runs against a private deep
copy, so if any operation fails a :class:`JsonPatchError` is raised and the
partially patched copy is discarded.  The caller's document and patch are
never mutated, and values taken from the patch are copied before insertion.

JSON Pointers are parsed strictly by :func:`parse_pointer`: a non-empty
pointer must start with ``/``, ``~1`` decodes to ``/`` and ``~0`` to ``~``
(in that order), and any other ``~`` escape is rejected.  Array indices must
be ``0`` or a decimal number without leading zeros; ``-`` (one past the last
element) is only accepted as the target of ``add``.

``test`` compares values with JSON semantics, so ``true`` does not equal
``1`` and ``1`` equals ``1.0``.

Only the Python standard library is used.
"""

import copy
import re
from typing import Any

__all__ = [
    "JsonPatchError",
    "JsonPointerError",
    "apply_patch",
    "parse_pointer",
    "resolve_pointer",
]

_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_INVALID_ESCAPE = re.compile(r"~(?![01])")


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or an operation cannot be applied."""


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer is malformed or cannot be resolved."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer {pointer!r} must be empty or start with '/'")
    if _INVALID_ESCAPE.search(pointer):
        raise JsonPointerError(f"pointer {pointer!r} has an invalid '~' escape")
    return [token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")]


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` refers to inside ``document``."""
    value = document
    for token in parse_pointer(pointer):
        value = _child(value, token, pointer)
    return value


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Apply ``patch`` to a copy of ``document`` and return the result.

    Raises :class:`JsonPatchError` without any visible effect if the patch is
    malformed or any operation fails.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for position, operation in enumerate(patch):
        try:
            working = _apply_operation(working, operation)
        except JsonPatchError as exc:
            raise type(exc)(f"operation {position}: {exc}") from None
    return working


def _apply_operation(document: Any, operation: Any) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("operation must be an object")
    op = _member(operation, "op")
    path = _member(operation, "path")
    if op == "add":
        return _add(document, path, copy.deepcopy(_member(operation, "value")))
    if op == "remove":
        _remove(document, path)
        return document
    if op == "replace":
        value = copy.deepcopy(_member(operation, "value"))
        if not parse_pointer(path):
            return value
        _remove(document, path)
        return _add(document, path, value)
    if op == "move":
        source = _member(operation, "from")
        source_tokens = parse_pointer(source)
        target_tokens = parse_pointer(path)
        if source_tokens == target_tokens:
            resolve_pointer(document, source)
            return document
        if target_tokens[: len(source_tokens)] == source_tokens:
            raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
        value = _remove(document, source)
        return _add(document, path, value)
    if op == "copy":
        value = copy.deepcopy(resolve_pointer(document, _member(operation, "from")))
        return _add(document, path, value)
    if op == "test":
        expected = _member(operation, "value")
        if not _json_equal(resolve_pointer(document, path), expected):
            raise JsonPatchError(f"test failed at {path!r}")
        return document
    raise JsonPatchError(f"unknown op {op!r}")


def _member(operation: dict[str, Any], name: str) -> Any:
    if name not in operation:
        raise JsonPatchError(f"operation is missing {name!r}")
    value = operation[name]
    if name != "value" and not isinstance(value, str):
        raise JsonPatchError(f"{name!r} must be a string")
    return value


def _add(document: Any, path: str, value: Any) -> Any:
    tokens = parse_pointer(path)
    if not tokens:
        return value
    parent = _parent(document, tokens, path)
    token = tokens[-1]
    if isinstance(parent, list):
        index = len(parent) if token == "-" else _array_index(token, path)
        if index > len(parent):
            raise JsonPointerError(f"index {index} out of range in {path!r}")
        parent.insert(index, value)
    else:
        parent[token] = value
    return document


def _remove(document: Any, path: str) -> Any:
    """Remove the value at ``path`` in place and return it."""
    tokens = parse_pointer(path)
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _parent(document, tokens, path)
    _child(parent, tokens[-1], path)
    if isinstance(parent, list):
        value = parent.pop(int(tokens[-1]))
    else:
        value = parent.pop(tokens[-1])
    return value


def _parent(document: Any, tokens: list[str], pointer: str) -> Any:
    parent = document
    for token in tokens[:-1]:
        parent = _child(parent, token, pointer)
    if not isinstance(parent, (dict, list)):
        raise JsonPointerError(f"parent of {pointer!r} is not an object or array")
    return parent


def _child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member {token!r} not found in {pointer!r}")
        return container[token]
    if isinstance(container, list):
        index = _array_index(token, pointer)
        if index >= len(container):
            raise JsonPointerError(f"index {index} out of range in {pointer!r}")
        return container[index]
    raise JsonPointerError(f"cannot traverse into a scalar at {pointer!r}")


def _array_index(token: str, pointer: str) -> int:
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r} in {pointer!r}")
    return int(token)


def _json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    return left == right
