"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON document and returns
the patched result.  The patch is atomic: every operation runs against a deep
copy of the input, so if any operation fails a :class:`JsonPatchError` is
raised, the partially patched copy is discarded and the caller's document is
never mutated.

Pointers are parsed by :func:`parse_pointer`, which unescapes ``~1`` to ``/``
and ``~0`` to ``~`` and rejects any other use of ``~``.  Array indices must be
``0`` or a decimal without leading zeros; ``-`` (one past the last element) is
accepted only as the target of ``add`` (and so ``move``/``copy``).
"""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping, Sequence
from typing import Any

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_ESCAPE_RE = re.compile(r"~(?![01])")
_END_OF_ARRAY = "-"

_REQUIRED_MEMBERS = {
    "add": ("path", "value"),
    "remove": ("path",),
    "replace": ("path", "value"),
    "move": ("from", "path"),
    "copy": ("from", "path"),
    "test": ("path", "value"),
}


class JsonPatchError(ValueError):
    """Raised for malformed patches, invalid pointers or failed operations."""


class JsonPointerError(JsonPatchError):
    """Raised for syntactically invalid or unresolvable JSON Pointers."""


class JsonPatchTestFailed(JsonPatchError):
    """Raised when a ``test`` operation does not match the document."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer {pointer!r} must be empty or start with '/'")
    tokens = pointer[1:].split("/")
    for token in tokens:
        if _ESCAPE_RE.search(token):
            raise JsonPointerError(f"pointer {pointer!r} has an invalid '~' escape")
    return [token.replace("~1", "/").replace("~0", "~") for token in tokens]


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` refers to inside ``document``."""
    return _get(document, parse_pointer(pointer), pointer)


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any]]) -> Any:
    """Apply ``patch`` to a copy of ``document`` and return the result.

    Either every operation succeeds or :class:`JsonPatchError` is raised and
    nothing observable changes.
    """
    if isinstance(patch, (str, bytes)) or not isinstance(patch, Sequence):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise type(exc)(f"operation {index}: {exc}") from exc
    return result


def _apply_operation(document: Any, operation: Mapping[str, Any]) -> Any:
    if not isinstance(operation, Mapping):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    if op not in _REQUIRED_MEMBERS:
        raise JsonPatchError(f"unknown op {op!r}")
    for member in _REQUIRED_MEMBERS[op]:
        if member not in operation:
            raise JsonPatchError(f"{op!r} operation is missing {member!r}")

    path = operation["path"]
    tokens = parse_pointer(path)
    if op == "add":
        return _add(document, tokens, copy.deepcopy(operation["value"]), path)
    if op == "remove":
        return _remove(document, tokens, path)[0]
    if op == "replace":
        return _replace(document, tokens, copy.deepcopy(operation["value"]), path)
    if op == "test":
        if not _json_equal(_get(document, tokens, path), operation["value"]):
            raise JsonPatchTestFailed(f"test failed at {path!r}")
        return document

    from_path = operation["from"]
    from_tokens = parse_pointer(from_path)
    if op == "copy":
        value = copy.deepcopy(_get(document, from_tokens, from_path))
        return _add(document, tokens, value, path)
    if len(tokens) > len(from_tokens) and tokens[: len(from_tokens)] == from_tokens:
        raise JsonPatchError(f"cannot move {from_path!r} into its own descendant {path!r}")
    if tokens == from_tokens:
        _get(document, from_tokens, from_path)
        return document
    document, value = _remove(document, from_tokens, from_path)
    return _add(document, tokens, value, path)


def _get(document: Any, tokens: list[str], pointer: str) -> Any:
    current = document
    for token in tokens:
        current = _child(current, token, pointer)
    return current


def _child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"pointer {pointer!r}: member {token!r} not found")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(container, token, pointer)]
    raise JsonPointerError(f"pointer {pointer!r}: cannot descend into a scalar at {token!r}")


def _array_index(array: list[Any], token: str, pointer: str, *, allow_end: bool = False) -> int:
    if allow_end and token == _END_OF_ARRAY:
        return len(array)
    if not _INDEX_RE.fullmatch(token):
        raise JsonPointerError(f"pointer {pointer!r}: invalid array index {token!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPointerError(f"pointer {pointer!r}: array index {index} out of range")
    return index


def _parent(document: Any, tokens: list[str], pointer: str) -> Any:
    parent = _get(document, tokens[:-1], pointer)
    if not isinstance(parent, (dict, list)):
        raise JsonPointerError(f"pointer {pointer!r}: parent is not a container")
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


def _remove(document: Any, tokens: list[str], pointer: str) -> tuple[Any, Any]:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _parent(document, tokens, pointer)
    if isinstance(parent, dict):
        if tokens[-1] not in parent:
            raise JsonPointerError(f"pointer {pointer!r}: member {tokens[-1]!r} not found")
        return document, parent.pop(tokens[-1])
    return document, parent.pop(_array_index(parent, tokens[-1], pointer))


def _replace(document: Any, tokens: list[str], value: Any, pointer: str) -> Any:
    if not tokens:
        return value
    parent = _parent(document, tokens, pointer)
    if isinstance(parent, dict):
        if tokens[-1] not in parent:
            raise JsonPointerError(f"pointer {pointer!r}: member {tokens[-1]!r} not found")
        parent[tokens[-1]] = value
    else:
        parent[_array_index(parent, tokens[-1], pointer)] = value
    return document


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values, treating booleans as distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    return left == right
