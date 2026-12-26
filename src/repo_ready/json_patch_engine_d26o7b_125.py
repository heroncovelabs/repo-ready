"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer validation.

Patches are applied to a deep copy of the document, so the caller's input is
never mutated. If any operation fails the working copy is discarded and a
``JsonPatchError`` is raised, which makes every patch atomic.
"""

import copy
import re
from typing import Any, Dict, List, Sequence

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer", "resolve_pointer"]

_ARRAY_INDEX = re.compile(r"^(0|[1-9][0-9]*)$")
_INVALID_ESCAPE = re.compile(r"~(?![01])")
_MISSING = object()


class JsonPatchError(ValueError):
    """Raised when a pointer or patch operation is invalid."""


def parse_pointer(pointer: str) -> List[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer must start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        if _INVALID_ESCAPE.search(raw):
            raise JsonPatchError(f"invalid escape sequence in pointer: {pointer!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def _array_index(container: list, token: str, *, allow_end: bool) -> int:
    if allow_end and token == "-":
        return len(container)
    if not _ARRAY_INDEX.match(token):
        raise JsonPatchError(f"invalid array index: {token!r}")
    index = int(token)
    limit = len(container) if allow_end else len(container) - 1
    if index > limit:
        raise JsonPatchError(f"array index out of range: {index}")
    return index


def _child(node: Any, token: str) -> Any:
    if isinstance(node, dict):
        if token not in node:
            raise JsonPatchError(f"member not found: {token!r}")
        return node[token]
    if isinstance(node, list):
        return node[_array_index(node, token, allow_end=False)]
    raise JsonPatchError(f"cannot traverse into scalar with token {token!r}")


def _walk(document: Any, tokens: Sequence[str]) -> Any:
    node = document
    for token in tokens:
        node = _child(node, token)
    return node


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value referenced by ``pointer`` without modifying ``document``."""
    return _walk(document, parse_pointer(pointer))


def _json_equal(left: Any, right: Any) -> bool:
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


def _add(document: Any, tokens: List[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(parent, key, allow_end=True), value)
    else:
        raise JsonPatchError(f"parent of {key!r} is not a container")
    return document


def _remove(document: Any, tokens: List[str]) -> Any:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _walk(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"member not found: {key!r}")
        return parent.pop(key)
    if isinstance(parent, list):
        return parent.pop(_array_index(parent, key, allow_end=False))
    raise JsonPatchError(f"parent of {key!r} is not a container")


def _require(operation: Dict[str, Any], field: str) -> Any:
    if field not in operation:
        raise JsonPatchError(f"operation {operation.get('op')!r} is missing {field!r}")
    return operation[field]


def _apply_operation(document: Any, operation: Dict[str, Any]) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("each operation must be an object")
    op = _require(operation, "op")
    path = parse_pointer(_require(operation, "path"))

    if op == "add":
        return _add(document, path, copy.deepcopy(_require(operation, "value")))
    if op == "remove":
        _remove(document, path)
        return document
    if op == "replace":
        value = copy.deepcopy(_require(operation, "value"))
        _walk(document, path)
        if not path:
            return value
        _remove(document, path)
        return _add(document, path, value)
    if op == "move":
        source = parse_pointer(_require(operation, "from"))
        if source == path:
            _walk(document, source)
            return document
        if path[: len(source)] == source:
            raise JsonPatchError("cannot move a location into one of its descendants")
        value = _remove(document, source)
        return _add(document, path, value)
    if op == "copy":
        source = parse_pointer(_require(operation, "from"))
        return _add(document, path, copy.deepcopy(_walk(document, source)))
    if op == "test":
        expected = _require(operation, "value")
        if not _json_equal(_walk(document, path), expected):
            raise JsonPatchError(f"test failed at {operation['path']!r}")
        return document
    raise JsonPatchError(f"unknown operation: {op!r}")


def apply_patch(document: Any, patch: Sequence[Dict[str, Any]]) -> Any:
    """Apply ``patch`` atomically and return the patched copy of ``document``.

    The input document is never mutated; on any failure a ``JsonPatchError``
    is raised and no partial result is exposed.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index} failed: {exc}") from exc
    return result
