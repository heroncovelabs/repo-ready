"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a list of patch operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON-like document built
from dicts, lists and scalars.  The patch is applied to a deep copy of the
document, so the caller's input is never mutated and the patch is atomic:
either every operation succeeds and the patched copy is returned, or a
:class:`JsonPatchError` is raised and nothing is changed.

Pointers follow RFC 6901: ``""`` is the whole document, every other pointer
starts with ``/``, and inside a reference token ``~1`` stands for ``/`` and
``~0`` for ``~``.  Array indices must be ``0`` or a decimal without leading
zeros; ``-`` (one past the last element) is accepted only as an ``add``
target.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping, Sequence
from typing import Any

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_ESCAPE_RE = re.compile(r"~(?![01])")
_APPEND = "-"
_REQUIRED_MEMBERS = {
    "add": ("value",),
    "remove": (),
    "replace": ("value",),
    "move": ("from",),
    "copy": ("from",),
    "test": ("value",),
}


class JsonPatchError(ValueError):
    """Raised for malformed patches or operations that cannot be applied."""


class JsonPointerError(JsonPatchError):
    """Raised for malformed pointers or pointers that do not resolve."""


class JsonPatchTestFailed(JsonPatchError):
    """Raised when a ``test`` operation finds a different value."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {pointer!r}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must start with '/': {pointer!r}")
    if _ESCAPE_RE.search(pointer):
        raise JsonPointerError(f"invalid '~' escape in pointer: {pointer!r}")
    return [token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")]


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` refers to inside ``document``."""
    value = document
    for token in parse_pointer(pointer):
        value = _child(value, token, pointer)
    return value


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any]]) -> Any:
    """Apply ``patch`` to a copy of ``document`` and return the result.

    The caller's ``document`` is never mutated.  If any operation fails, a
    :class:`JsonPatchError` is raised and no partial result is exposed.
    """
    if isinstance(patch, (str, bytes)) or not isinstance(patch, Sequence):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for position, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as error:
            raise type(error)(f"operation {position}: {error}") from error
    return result


def _apply_operation(document: Any, operation: Mapping[str, Any]) -> Any:
    if not isinstance(operation, Mapping):
        raise JsonPatchError(f"operation must be an object, got {operation!r}")
    op = operation.get("op")
    if op not in _REQUIRED_MEMBERS:
        raise JsonPatchError(f"unknown op {op!r}")
    for member in ("path", *_REQUIRED_MEMBERS[op]):
        if member not in operation:
            raise JsonPatchError(f"{op!r} operation is missing {member!r}")
    path = operation["path"]
    tokens = parse_pointer(path)

    if op == "add":
        return _add(document, tokens, copy.deepcopy(operation["value"]), path)
    if op == "remove":
        _remove(document, tokens, path)
        return document
    if op == "replace":
        if tokens:
            _remove(document, tokens, path)
        return _add(document, tokens, copy.deepcopy(operation["value"]), path)
    if op == "test":
        actual = resolve_pointer(document, path)
        if not _json_equal(actual, operation["value"]):
            raise JsonPatchTestFailed(
                f"test failed at {path!r}: expected {operation['value']!r}, got {actual!r}"
            )
        return document

    source = operation["from"]
    source_tokens = parse_pointer(source)
    if op == "copy":
        value = copy.deepcopy(resolve_pointer(document, source))
        return _add(document, tokens, value, path)
    if source_tokens == tokens:
        resolve_pointer(document, source)
        return document
    if tokens[: len(source_tokens)] == source_tokens:
        raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
    value = _remove(document, source_tokens, source)
    return _add(document, tokens, value, path)


def _add(document: Any, tokens: list[str], value: Any, pointer: str) -> Any:
    if not tokens:
        return value
    parent = _parent(document, tokens, pointer)
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    elif token == _APPEND:
        parent.append(value)
    else:
        parent.insert(_index(token, len(parent) + 1, pointer), value)
    return document


def _remove(document: Any, tokens: list[str], pointer: str) -> Any:
    if not tokens:
        raise JsonPointerError("cannot remove the whole document")
    parent = _parent(document, tokens, pointer)
    token = tokens[-1]
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPointerError(f"member {token!r} not found at {pointer!r}")
        return parent.pop(token)
    return parent.pop(_index(token, len(parent), pointer))


def _parent(document: Any, tokens: list[str], pointer: str) -> dict[str, Any] | list[Any]:
    parent = document
    for token in tokens[:-1]:
        parent = _child(parent, token, pointer)
    if not isinstance(parent, (dict, list)):
        raise JsonPointerError(f"parent of {pointer!r} is not an object or array")
    return parent


def _child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member {token!r} not found at {pointer!r}")
        return container[token]
    if isinstance(container, list):
        return container[_index(token, len(container), pointer)]
    raise JsonPointerError(f"cannot traverse into scalar at {pointer!r}")


def _index(token: str, limit: int, pointer: str) -> int:
    """Parse an array index token that must be below ``limit``."""
    if not _INDEX_RE.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r} at {pointer!r}")
    index = int(token)
    if index >= limit:
        raise JsonPointerError(f"array index {index} out of range at {pointer!r}")
    return index


def _json_equal(left: Any, right: Any) -> bool:
    """Compare values with JSON semantics (``True`` is not ``1``)."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    return left == right
