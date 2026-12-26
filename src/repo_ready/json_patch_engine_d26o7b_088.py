"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a list of patch operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) and returns the patched
document.  The patch is atomic: operations run against a deep copy of the
input, so if any operation fails the copy is discarded, a
:class:`JsonPatchError` is raised and the caller's document is left exactly
as it was.  The caller's document and patch are never mutated, and values
taken from the patch are copied so the result never aliases them.

Pointers are parsed by :func:`parse_pointer`, which unescapes ``~1`` to ``/``
and ``~0`` to ``~`` and rejects any other use of ``~``.  Array indices must be
``0`` or a decimal number without leading zeros; ``-`` (one past the end) is
accepted only as the target of ``add``.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping, Sequence
from typing import Any

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_BAD_ESCAPE_RE = re.compile(r"~(?![01])")
_END_OF_ARRAY = "-"
_OPERATIONS = frozenset({"add", "remove", "replace", "move", "copy", "test"})
_NEEDS_VALUE = frozenset({"add", "replace", "test"})
_NEEDS_FROM = frozenset({"move", "copy"})


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or cannot be applied."""


class JsonPointerError(JsonPatchError):
    """Raised for malformed pointers or pointers that do not resolve."""


class JsonPatchTestFailed(JsonPatchError):
    """Raised when a ``test`` operation finds a different value."""


def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Split a JSON Pointer into its unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer {pointer!r} must be empty or start with '/'")
    return tuple(_unescape(token, pointer) for token in pointer[1:].split("/"))


def escape_token(token: str) -> str:
    """Escape one reference token for use inside a JSON Pointer."""
    return token.replace("~", "~0").replace("/", "~1")


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` refers to inside ``document``."""
    return _walk(document, parse_pointer(pointer))


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any]]) -> Any:
    """Apply ``patch`` to a copy of ``document`` and return the result.

    Either every operation succeeds or :class:`JsonPatchError` (or one of its
    subclasses) is raised and no change is visible to the caller.
    """
    if not isinstance(patch, list):
        raise JsonPatchError(f"patch must be a list of operations, got {type(patch).__name__}")
    result = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise type(exc)(f"operation {index}: {exc}") from exc
    return result


def _unescape(token: str, pointer: str) -> str:
    if _BAD_ESCAPE_RE.search(token):
        raise JsonPointerError(f"pointer {pointer!r} has an invalid '~' escape")
    return token.replace("~1", "/").replace("~0", "~")


def _format(tokens: tuple[str, ...]) -> str:
    return "".join("/" + escape_token(token) for token in tokens)


def _array_index(array: list[Any], token: str, tokens: tuple[str, ...], *, for_add: bool = False) -> int:
    if for_add and token == _END_OF_ARRAY:
        return len(array)
    if not _INDEX_RE.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r} at {_format(tokens)!r}")
    index = int(token)
    limit = len(array) if for_add else len(array) - 1
    if index > limit:
        raise JsonPointerError(f"array index {index} out of range at {_format(tokens)!r}")
    return index


def _walk(document: Any, tokens: tuple[str, ...]) -> Any:
    current = document
    for depth, token in enumerate(tokens):
        here = tokens[: depth + 1]
        if isinstance(current, dict):
            if token not in current:
                raise JsonPointerError(f"no member at {_format(here)!r}")
            current = current[token]
        elif isinstance(current, list):
            current = current[_array_index(current, token, here)]
        else:
            raise JsonPointerError(f"cannot traverse into a scalar at {_format(here)!r}")
    return current


def _container(document: Any, tokens: tuple[str, ...]) -> Any:
    parent = _walk(document, tokens[:-1])
    if not isinstance(parent, (dict, list)):
        raise JsonPointerError(f"parent of {_format(tokens)!r} is not an object or array")
    return parent


def _add(document: Any, tokens: tuple[str, ...], value: Any) -> Any:
    if not tokens:
        return value
    parent = _container(document, tokens)
    if isinstance(parent, dict):
        parent[tokens[-1]] = value
    else:
        parent.insert(_array_index(parent, tokens[-1], tokens, for_add=True), value)
    return document


def _remove(document: Any, tokens: tuple[str, ...]) -> Any:
    if not tokens:
        raise JsonPointerError("cannot remove the document root")
    parent = _container(document, tokens)
    if isinstance(parent, dict):
        if tokens[-1] not in parent:
            raise JsonPointerError(f"no member at {_format(tokens)!r}")
        return parent.pop(tokens[-1])
    return parent.pop(_array_index(parent, tokens[-1], tokens))


def _replace(document: Any, tokens: tuple[str, ...], value: Any) -> Any:
    if not tokens:
        return value
    parent = _container(document, tokens)
    if isinstance(parent, dict):
        if tokens[-1] not in parent:
            raise JsonPointerError(f"no member at {_format(tokens)!r}")
        parent[tokens[-1]] = value
    else:
        parent[_array_index(parent, tokens[-1], tokens)] = value
    return document


def _json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_json_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(v, right[k]) for k, v in left.items())
    return type(left) is type(right) and left == right


def _apply_operation(document: Any, operation: Mapping[str, Any]) -> Any:
    if not isinstance(operation, Mapping):
        raise JsonPatchError(f"operation must be an object, got {type(operation).__name__}")
    op = operation.get("op")
    if op not in _OPERATIONS:
        raise JsonPatchError(f"unknown op {op!r}")
    if "path" not in operation:
        raise JsonPatchError(f"{op!r} requires 'path'")
    if op in _NEEDS_VALUE and "value" not in operation:
        raise JsonPatchError(f"{op!r} requires 'value'")
    if op in _NEEDS_FROM and "from" not in operation:
        raise JsonPatchError(f"{op!r} requires 'from'")

    path = parse_pointer(operation["path"])
    if op == "add":
        return _add(document, path, copy.deepcopy(operation["value"]))
    if op == "remove":
        _remove(document, path)
        return document
    if op == "replace":
        return _replace(document, path, copy.deepcopy(operation["value"]))
    if op == "test":
        if not _json_equal(_walk(document, path), operation["value"]):
            raise JsonPatchTestFailed(f"value at {_format(path)!r} does not match")
        return document

    source = parse_pointer(operation["from"])
    if op == "copy":
        return _add(document, path, copy.deepcopy(_walk(document, source)))
    if path == source:
        _walk(document, source)
        return document
    if path[: len(source)] == source:
        raise JsonPatchError(f"cannot move {_format(source)!r} into its own descendant {_format(path)!r}")
    return _add(document, path, _remove(document, source))
