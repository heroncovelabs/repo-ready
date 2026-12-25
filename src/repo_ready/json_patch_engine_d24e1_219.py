"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a deep copy of the input
document and returns the patched copy.  The caller's document is never
mutated.  Application is atomic: if any operation fails, a
:class:`JsonPatchError` is raised and no partial result escapes.

JSON Pointers are parsed by :func:`parse_pointer`, which unescapes ``~1`` to
``/`` and ``~0`` to ``~`` and rejects any other ``~`` sequence.  Array
indices must be ``0`` or a decimal number without leading zeros; ``-``
(the position past the last element) is only accepted as an ``add`` target.
"""

from __future__ import annotations

import copy
import re
from typing import Any

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer", "resolve_pointer"]

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_ESCAPE_RE = re.compile(r"~(?![01])")
_REQUIRED_MEMBERS = {
    "add": ("value",),
    "remove": (),
    "replace": ("value",),
    "move": ("from",),
    "copy": ("from",),
    "test": ("value",),
}


class JsonPatchError(ValueError):
    """Raised when a pointer or patch operation is invalid or cannot apply."""


def parse_pointer(pointer: str) -> list[str]:
    """Split a JSON Pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    tokens = pointer[1:].split("/")
    for token in tokens:
        if _ESCAPE_RE.search(token):
            raise JsonPatchError(f"pointer {pointer!r} contains an invalid '~' escape")
    return [token.replace("~1", "/").replace("~0", "~") for token in tokens]


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` refers to inside ``document``."""
    target = document
    for token in parse_pointer(pointer):
        target = _child(target, token, pointer)
    return target


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Apply ``patch`` to a copy of ``document`` and return the result."""
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for position, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {position} failed: {exc}") from exc
    return result


def _apply_operation(document: Any, operation: Any) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    if op not in _REQUIRED_MEMBERS:
        raise JsonPatchError(f"unknown op {op!r}")
    if not isinstance(operation.get("path"), str):
        raise JsonPatchError(f"{op!r} requires a string 'path'")
    for member in _REQUIRED_MEMBERS[op]:
        if member not in operation:
            raise JsonPatchError(f"{op!r} requires {member!r}")
    path = operation["path"]

    if op == "add":
        return _add(document, path, copy.deepcopy(operation["value"]))
    if op == "remove":
        _remove(document, path)
        return document
    if op == "replace":
        return _replace(document, path, copy.deepcopy(operation["value"]))
    if op == "test":
        actual = resolve_pointer(document, path)
        if not _json_equal(actual, operation["value"]):
            raise JsonPatchError(f"test failed at {path!r}")
        return document

    source = operation["from"]
    if not isinstance(source, str):
        raise JsonPatchError(f"{op!r} requires a string 'from'")
    if op == "copy":
        return _add(document, path, copy.deepcopy(resolve_pointer(document, source)))
    source_tokens = parse_pointer(source)
    path_tokens = parse_pointer(path)
    if source_tokens == path_tokens:
        resolve_pointer(document, source)
        return document
    if path_tokens[: len(source_tokens)] == source_tokens:
        raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
    return _add(document, path, _remove(document, source))


def _child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} not found for pointer {pointer!r}")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(container, token, pointer)]
    raise JsonPatchError(f"cannot traverse into a scalar for pointer {pointer!r}")


def _array_index(array: list[Any], token: str, pointer: str, *, insert: bool = False) -> int:
    if insert and token == "-":
        return len(array)
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r} in pointer {pointer!r}")
    index = int(token)
    limit = len(array) if insert else len(array) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range in pointer {pointer!r}")
    return index


def _parent(document: Any, path: str) -> tuple[Any, str]:
    tokens = parse_pointer(path)
    parent = document
    for token in tokens[:-1]:
        parent = _child(parent, token, path)
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError(f"parent of {path!r} is not an object or array")
    return parent, tokens[-1]


def _add(document: Any, path: str, value: Any) -> Any:
    if path == "":
        return value
    parent, token = _parent(document, path)
    if isinstance(parent, dict):
        parent[token] = value
    else:
        parent.insert(_array_index(parent, token, path, insert=True), value)
    return document


def _remove(document: Any, path: str) -> Any:
    if path == "":
        raise JsonPatchError("cannot remove the document root")
    parent, token = _parent(document, path)
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"member {token!r} not found for pointer {path!r}")
        return parent.pop(token)
    return parent.pop(_array_index(parent, token, path))


def _replace(document: Any, path: str, value: Any) -> Any:
    if path == "":
        return value
    parent, token = _parent(document, path)
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"member {token!r} not found for pointer {path!r}")
        parent[token] = value
    else:
        parent[_array_index(parent, token, path)] = value
    return document


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values, keeping booleans distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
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
