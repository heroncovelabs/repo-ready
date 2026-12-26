"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer validation.

``apply_patch`` never mutates the caller's document or patch values. All
operations run against a deep copy; if any operation fails the copy is
discarded and a ``JsonPatchError`` is raised, so a patch is applied either
completely or not at all.
"""

from __future__ import annotations

import copy
from typing import Any

__all__ = [
    "JsonPatchError",
    "JsonPointerError",
    "apply_patch",
    "parse_pointer",
    "resolve_pointer",
]

_MISSING = object()
_OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or cannot be applied."""


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer is malformed or does not resolve."""


def parse_pointer(pointer: str) -> list[str]:
    """Split a JSON Pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    return [_unescape(token, pointer) for token in pointer[1:].split("/")]


def _unescape(token: str, pointer: str) -> str:
    out: list[str] = []
    i = 0
    while i < len(token):
        char = token[i]
        if char == "~":
            nxt = token[i + 1 : i + 2]
            if nxt == "0":
                out.append("~")
            elif nxt == "1":
                out.append("/")
            else:
                raise JsonPointerError(f"invalid escape sequence in pointer {pointer!r}")
            i += 2
        else:
            out.append(char)
            i += 1
    return "".join(out)


def _array_index(token: str, length: int, *, allow_end: bool) -> int:
    """Validate an array reference token and return its integer index.

    ``allow_end`` permits ``-`` and ``length`` (append position) for ``add``.
    """
    if token == "-":
        if allow_end:
            return length
        raise JsonPointerError("'-' refers to a nonexistent array element")
    if not token.isdigit() or not token.isascii() or (len(token) > 1 and token[0] == "0"):
        raise JsonPointerError(f"invalid array index {token!r}")
    index = int(token)
    limit = length if allow_end else length - 1
    if index > limit:
        raise JsonPointerError(f"array index {index} out of range (length {length})")
    return index


def _child(container: Any, token: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member {token!r} not found")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(token, len(container), allow_end=False)]
    raise JsonPointerError(f"cannot traverse into {type(container).__name__} with {token!r}")


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value referenced by ``pointer`` without modifying ``document``."""
    target = document
    for token in parse_pointer(pointer):
        target = _child(target, token)
    return target


def _split_parent(document: Any, pointer: str) -> tuple[Any, str]:
    tokens = parse_pointer(pointer)
    if not tokens:
        raise JsonPointerError("the root has no parent")
    parent = document
    for token in tokens[:-1]:
        try:
            parent = _child(parent, token)
        except JsonPointerError as exc:
            raise JsonPointerError(f"parent of {pointer!r} does not exist: {exc}") from exc
    if not isinstance(parent, (dict, list)):
        raise JsonPointerError(f"parent of {pointer!r} is not a container")
    return parent, tokens[-1]


def _add(document: Any, pointer: str, value: Any) -> Any:
    if pointer == "":
        return value
    parent, token = _split_parent(document, pointer)
    if isinstance(parent, dict):
        parent[token] = value
    else:
        parent.insert(_array_index(token, len(parent), allow_end=True), value)
    return document


def _remove(document: Any, pointer: str) -> tuple[Any, Any]:
    """Remove the target; return the updated document and the removed value."""
    if pointer == "":
        raise JsonPointerError("cannot remove the document root")
    parent, token = _split_parent(document, pointer)
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPointerError(f"member {token!r} not found")
        return document, parent.pop(token)
    return document, parent.pop(_array_index(token, len(parent), allow_end=False))


def _json_equal(left: Any, right: Any) -> bool:
    """Compare per RFC 6902 section 4.6 (booleans are distinct from numbers)."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    return left == right


def _field(operation: dict, name: str) -> Any:
    value = operation.get(name, _MISSING)
    if value is _MISSING:
        raise JsonPatchError(f"operation {operation.get('op')!r} requires {name!r}")
    return value


def _apply_operation(document: Any, operation: Any) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("each operation must be an object")
    op = operation.get("op")
    if op not in _OPERATIONS:
        raise JsonPatchError(f"unknown operation {op!r}")
    path = _field(operation, "path")
    parse_pointer(path)

    if op == "add":
        return _add(document, path, copy.deepcopy(_field(operation, "value")))
    if op == "remove":
        return _remove(document, path)[0]
    if op == "replace":
        value = copy.deepcopy(_field(operation, "value"))
        resolve_pointer(document, path)
        if path == "":
            return value
        document, _ = _remove(document, path)
        return _add(document, path, value)
    if op == "test":
        if not _json_equal(resolve_pointer(document, path), _field(operation, "value")):
            raise JsonPatchError(f"test failed at {path!r}")
        return document

    source = _field(operation, "from")
    parse_pointer(source)
    if op == "copy":
        return _add(document, path, copy.deepcopy(resolve_pointer(document, source)))
    # move
    if path.startswith(source + "/"):
        raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
    if path == source:
        resolve_pointer(document, source)
        return document
    document, value = _remove(document, source)
    return _add(document, path, value)


def apply_patch(document: Any, patch: list[dict]) -> Any:
    """Apply ``patch`` atomically and return the patched copy of ``document``.

    The input document is never modified. On any failure a ``JsonPatchError``
    is raised and no partial result is exposed.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            working = _apply_operation(working, operation)
        except JsonPatchError as exc:
            raise type(exc)(f"operation {index} failed: {exc}") from exc
    return working
