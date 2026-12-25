"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer validation.

``apply_patch`` works on a deep copy of the caller's document, so a patch is
atomic: either every operation succeeds and the patched copy is returned, or a
``JsonPatchError`` is raised and the caller's document is left untouched.
"""

from __future__ import annotations

import copy
import re
from typing import Any, Iterable, List, Mapping, Tuple

__all__ = ["JsonPatchError", "parse_pointer", "resolve_pointer", "apply_patch"]

_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_INVALID_ESCAPE = re.compile(r"~(?![01])")
_MISSING = object()


class JsonPatchError(ValueError):
    """Raised when a pointer or patch operation is invalid or cannot be applied."""


def parse_pointer(pointer: str) -> List[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    if _INVALID_ESCAPE.search(pointer):
        raise JsonPatchError(f"pointer {pointer!r} contains an invalid '~' escape")
    # ~1 must be decoded before ~0 so that "~01" becomes "~1", not "/".
    return [token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")]


def _array_index(token: str, array: list, *, allow_end: bool) -> int:
    """Convert ``token`` to a list index, appending at ``len`` only if allowed."""
    if token == "-" and allow_end:
        return len(array)
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range")
    return index


def _child(container: Any, token: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} does not exist")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(token, container, allow_end=False)]
    raise JsonPatchError(f"cannot traverse into {type(container).__name__} with {token!r}")


def _walk(document: Any, tokens: Iterable[str]) -> Any:
    for token in tokens:
        document = _child(document, token)
    return document


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` references in ``document`` without mutating it."""
    return _walk(document, parse_pointer(pointer))


def _json_equal(left: Any, right: Any) -> bool:
    """Compare per RFC 6902 ``test`` semantics (booleans are not numbers)."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    return left == right


def _add(document: Any, tokens: List[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(key, parent, allow_end=True), value)
    else:
        raise JsonPatchError(f"parent of {key!r} is not a container")
    return document


def _remove(document: Any, tokens: List[str]) -> Tuple[Any, Any]:
    """Remove the target and return ``(document, removed_value)``."""
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _walk(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"member {key!r} does not exist")
        return document, parent.pop(key)
    if isinstance(parent, list):
        return document, parent.pop(_array_index(key, parent, allow_end=False))
    raise JsonPatchError(f"parent of {key!r} is not a container")


def _replace(document: Any, tokens: List[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, list):
        parent[_array_index(key, parent, allow_end=False)] = value
    else:
        _child(parent, key)
        parent[key] = value
    return document


def _require(operation: Mapping[str, Any], field: str) -> Any:
    value = operation.get(field, _MISSING)
    if value is _MISSING:
        raise JsonPatchError(f"operation {operation.get('op')!r} requires {field!r}")
    return value


def _apply_operation(document: Any, operation: Any) -> Any:
    if not isinstance(operation, Mapping):
        raise JsonPatchError("each patch operation must be an object")
    op = _require(operation, "op")
    tokens = parse_pointer(_require(operation, "path"))

    if op == "add":
        return _add(document, tokens, copy.deepcopy(_require(operation, "value")))
    if op == "remove":
        return _remove(document, tokens)[0]
    if op == "replace":
        return _replace(document, tokens, copy.deepcopy(_require(operation, "value")))
    if op == "test":
        expected = _require(operation, "value")
        if not _json_equal(_walk(document, tokens), expected):
            raise JsonPatchError(f"test failed at {operation['path']!r}")
        return document
    if op in ("move", "copy"):
        source = parse_pointer(_require(operation, "from"))
        if op == "copy":
            return _add(document, tokens, copy.deepcopy(_walk(document, source)))
        if tokens == source:
            _walk(document, source)
            return document
        if tokens[: len(source)] == source:
            raise JsonPatchError("cannot move a value into one of its own descendants")
        document, value = _remove(document, source)
        return _add(document, tokens, value)
    raise JsonPatchError(f"unknown operation {op!r}")


def apply_patch(document: Any, patch: List[Any]) -> Any:
    """Apply ``patch`` to a copy of ``document`` and return the patched copy.

    Any failure raises ``JsonPatchError`` and discards all earlier operations,
    leaving ``document`` exactly as it was passed in.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for operation in patch:
        working = _apply_operation(working, operation)
    return working
