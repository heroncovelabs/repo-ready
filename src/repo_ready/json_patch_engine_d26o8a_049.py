"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer validation.

``apply_patch`` works on a deep copy of the caller's document, so the input
is never mutated and a failure in any operation leaves no partial changes
behind: either every operation succeeds or the whole patch is rolled back.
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

_VALUE_OPS = {"add", "replace", "test"}
_FROM_OPS = {"move", "copy"}
_ALL_OPS = _VALUE_OPS | _FROM_OPS | {"remove"}


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or cannot be applied."""


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer is malformed or does not resolve."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    return [_unescape(token, pointer) for token in pointer[1:].split("/")]


def _unescape(token: str, pointer: str) -> str:
    # Validate every '~' before unescaping; '~1' must become '/' before
    # '~0' becomes '~' so that '~01' decodes to '~1' rather than '/'.
    index = token.find("~")
    while index != -1:
        if token[index + 1 : index + 2] not in ("0", "1"):
            raise JsonPointerError(f"invalid escape sequence in pointer: {pointer!r}")
        index = token.find("~", index + 2)
    return token.replace("~1", "/").replace("~0", "~")


def _array_index(token: str, array: list, *, allow_end: bool) -> int:
    """Convert ``token`` to a list index, rejecting anything RFC 6901 forbids.

    ``allow_end`` permits ``-`` and ``len(array)``, which only ``add`` accepts.
    """
    if token == "-":
        if allow_end:
            return len(array)
        raise JsonPointerError("'-' refers to a nonexistent array element")
    if not token.isascii() or not token.isdigit() or (len(token) > 1 and token[0] == "0"):
        raise JsonPointerError(f"invalid array index: {token!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPointerError(f"array index out of range: {index}")
    return index


def _child(container: Any, token: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member not found: {token!r}")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(token, container, allow_end=False)]
    raise JsonPointerError(f"cannot traverse into scalar with token {token!r}")


def _walk(document: Any, tokens: list[str]) -> Any:
    for token in tokens:
        document = _child(document, token)
    return document


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` refers to without modifying ``document``."""
    return _walk(document, parse_pointer(pointer))


def _json_equal(left: Any, right: Any) -> bool:
    # Python treats True == 1, but JSON booleans and numbers never compare equal.
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    return left == right


def _add(document: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(key, parent, allow_end=True), value)
    else:
        raise JsonPointerError(f"parent of {key!r} is not a container")
    return document


def _remove(document: Any, tokens: list[str]) -> tuple[Any, Any]:
    """Remove the target and return ``(document, removed_value)``."""
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _walk(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPointerError(f"member not found: {key!r}")
        return document, parent.pop(key)
    if isinstance(parent, list):
        return document, parent.pop(_array_index(key, parent, allow_end=False))
    raise JsonPointerError(f"parent of {key!r} is not a container")


def _require(operation: dict, member: str, index: int) -> Any:
    if member not in operation:
        raise JsonPatchError(f"operation {index} is missing {member!r}")
    return operation[member]


def _apply_operation(document: Any, operation: Any, index: int) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation {index} must be an object")
    op = _require(operation, "op", index)
    if op not in _ALL_OPS:
        raise JsonPatchError(f"operation {index} has unknown op {op!r}")
    path = parse_pointer(_require(operation, "path", index))

    if op == "add":
        return _add(document, path, copy.deepcopy(_require(operation, "value", index)))
    if op == "remove":
        return _remove(document, path)[0]
    if op == "replace":
        value = copy.deepcopy(_require(operation, "value", index))
        if not path:
            return value
        document, _ = _remove(document, path)
        return _add(document, path, value)
    if op == "test":
        expected = _require(operation, "value", index)
        if not _json_equal(_walk(document, path), expected):
            raise JsonPatchError(f"test failed at operation {index}")
        return document

    source = parse_pointer(_require(operation, "from", index))
    if op == "copy":
        return _add(document, path, copy.deepcopy(_walk(document, source)))
    # move
    if source == path:
        _walk(document, source)
        return document
    if path[: len(source)] == source:
        raise JsonPatchError(f"operation {index} cannot move a location into its own child")
    document, value = _remove(document, source)
    return _add(document, path, value)


def apply_patch(document: Any, patch: list[dict]) -> Any:
    """Apply an RFC 6902 ``patch`` to ``document`` and return the result.

    The caller's ``document`` is never mutated. If any operation fails, a
    ``JsonPatchError`` is raised and no partial result is exposed.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        working = _apply_operation(working, operation, index)
    return working
