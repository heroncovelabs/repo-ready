"""Apply RFC 6902 JSON Patch documents addressed by RFC 6901 JSON Pointers.

Pure standard library.  :func:`apply_patch` is atomic: every operation runs
against a private deep copy of the document, so the caller's input is never
mutated and a failing operation discards all earlier ones in the same patch.
For example::

    apply_patch({"a": [1, 2]}, [
        {"op": "add", "path": "/a/-", "value": 3},
        {"op": "test", "path": "/a/0", "value": 1},
    ])
    # -> {"a": [1, 2, 3]}

Any invalid pointer, unknown operation, missing member, out-of-range or
malformed array index, failed ``test`` or move of a location into one of its
own descendants raises :class:`JsonPatchError`.
"""

import copy
import re
from typing import Any

__all__ = ["JsonPatchError", "parse_pointer", "resolve_pointer", "apply_patch"]

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_BAD_ESCAPE_RE = re.compile(r"~(?![01])")
_REQUIRED_MEMBERS = {
    "add": ("value",),
    "remove": (),
    "replace": ("value",),
    "move": ("from",),
    "copy": ("from",),
    "test": ("value",),
}


class JsonPatchError(ValueError):
    """Raised when a pointer or patch operation cannot be applied."""


def parse_pointer(pointer: str) -> list[str]:
    """Split a JSON Pointer into unescaped reference tokens.

    ``""`` addresses the whole document.  ``~1`` decodes to ``/`` and ``~0``
    to ``~`` (in that order, so ``~01`` becomes ``~1``); any other ``~``
    sequence is rejected.
    """
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer must be empty or start with '/': {pointer!r}")
    if _BAD_ESCAPE_RE.search(pointer):
        raise JsonPatchError(f"invalid '~' escape in pointer: {pointer!r}")
    return [token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")]


def _array_index(array: list, token: str, *, allow_end: bool) -> int:
    """Return the list index for ``token``; ``allow_end`` permits ``-`` and ``len``."""
    if token == "-":
        if allow_end:
            return len(array)
        raise JsonPatchError("'-' does not address an existing array element")
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index: {token!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range")
    return index


def _child(container: Any, token: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} not found")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(container, token, allow_end=False)]
    raise JsonPatchError(f"cannot traverse into {type(container).__name__} with {token!r}")


def _walk(document: Any, tokens: list[str]) -> Any:
    for token in tokens:
        document = _child(document, token)
    return document


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` without modifying ``document``."""
    return _walk(document, parse_pointer(pointer))


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values, keeping booleans distinct from numbers."""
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
        parent.insert(_array_index(parent, key, allow_end=True), value)
    else:
        raise JsonPatchError(f"cannot add member to {type(parent).__name__}")
    return document


def _remove(document: Any, tokens: list[str]) -> tuple[Any, Any]:
    """Remove the target and return ``(document, removed_value)``."""
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _walk(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"member {key!r} not found")
        return document, parent.pop(key)
    if isinstance(parent, list):
        return document, parent.pop(_array_index(parent, key, allow_end=False))
    raise JsonPatchError(f"cannot remove member from {type(parent).__name__}")


def _replace(document: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"member {key!r} not found")
        parent[key] = value
    elif isinstance(parent, list):
        parent[_array_index(parent, key, allow_end=False)] = value
    else:
        raise JsonPatchError(f"cannot replace member of {type(parent).__name__}")
    return document


def _apply_operation(document: Any, operation: Any) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("each operation must be an object")
    op = operation.get("op")
    if op not in _REQUIRED_MEMBERS:
        raise JsonPatchError(f"unknown operation: {op!r}")
    for member in ("path", *_REQUIRED_MEMBERS[op]):
        if member not in operation:
            raise JsonPatchError(f"{op!r} operation requires {member!r}")
    path = parse_pointer(operation["path"])

    if op == "add":
        return _add(document, path, copy.deepcopy(operation["value"]))
    if op == "remove":
        return _remove(document, path)[0]
    if op == "replace":
        return _replace(document, path, copy.deepcopy(operation["value"]))
    if op == "test":
        if not _json_equal(_walk(document, path), operation["value"]):
            raise JsonPatchError(f"test failed at {operation['path']!r}")
        return document

    source = parse_pointer(operation["from"])
    if op == "copy":
        return _add(document, path, copy.deepcopy(_walk(document, source)))
    if path[: len(source)] == source and len(path) > len(source):
        raise JsonPatchError("cannot move a location into one of its descendants")
    if path == source:
        _walk(document, source)
        return document
    document, value = _remove(document, source)
    return _add(document, path, value)


def apply_patch(document: Any, patch: list) -> Any:
    """Return a patched copy of ``document``; raise :class:`JsonPatchError` on failure.

    The patch is all-or-nothing: on error no partial result escapes and the
    caller's ``document`` is left exactly as it was.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for operation in patch:
        working = _apply_operation(working, operation)
    return working
