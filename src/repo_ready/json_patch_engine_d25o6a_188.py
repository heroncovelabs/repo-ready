"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer handling.

``apply_patch`` never mutates the caller's document: every operation runs
against a deep copy, which is only returned once the whole patch succeeds.
Any failure raises ``JsonPatchError`` and discards the partial result, so a
patch is applied atomically or not at all.
"""

import copy
import re
from typing import Any, List, Mapping

_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_INVALID_ESCAPE = re.compile(r"~(?![01])")


class JsonPatchError(ValueError):
    """Raised when a pointer or patch operation is invalid or cannot apply."""


def parse_pointer(pointer: str) -> List[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {pointer!r}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer must start with '/': {pointer!r}")
    tokens = pointer[1:].split("/")
    for token in tokens:
        if _INVALID_ESCAPE.search(token):
            raise JsonPatchError(f"invalid escape in pointer: {pointer!r}")
    return [token.replace("~1", "/").replace("~0", "~") for token in tokens]


def _array_index(container: List[Any], token: str, allow_end: bool) -> int:
    """Resolve ``token`` to a list index; ``allow_end`` permits appending."""
    if token == "-":
        if allow_end:
            return len(container)
        raise JsonPatchError("'-' index is only valid for add")
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPatchError(f"invalid array index: {token!r}")
    index = int(token)
    limit = len(container) if allow_end else len(container) - 1
    if index > limit:
        raise JsonPatchError(f"array index out of range: {index}")
    return index


def _child(container: Any, token: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"missing member: {token!r}")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(container, token, allow_end=False)]
    raise JsonPatchError(f"cannot traverse into scalar with {token!r}")


def _resolve(document: Any, tokens: List[str]) -> Any:
    value = document
    for token in tokens:
        value = _child(value, token)
    return value


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value referenced by ``pointer`` without modifying anything."""
    return _resolve(document, parse_pointer(pointer))


def _parent(document: Any, tokens: List[str]) -> Any:
    parent = document
    for token in tokens[:-1]:
        parent = _child(parent, token)
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError("parent of target is not a container")
    return parent


def _add(document: Any, tokens: List[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _parent(document, tokens)
    if isinstance(parent, dict):
        parent[tokens[-1]] = value
    else:
        parent.insert(_array_index(parent, tokens[-1], allow_end=True), value)
    return document


def _remove(document: Any, tokens: List[str]) -> Any:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _parent(document, tokens)
    if isinstance(parent, dict):
        if tokens[-1] not in parent:
            raise JsonPatchError(f"missing member: {tokens[-1]!r}")
        return parent.pop(tokens[-1])
    return parent.pop(_array_index(parent, tokens[-1], allow_end=False))


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values per RFC 6902, so booleans never equal numbers."""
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


def _field(operation: Mapping[str, Any], name: str) -> Any:
    if name not in operation:
        raise JsonPatchError(f"operation missing {name!r}: {operation!r}")
    return operation[name]


def _apply_operation(document: Any, operation: Mapping[str, Any]) -> Any:
    if not isinstance(operation, Mapping):
        raise JsonPatchError(f"operation must be an object: {operation!r}")
    op = _field(operation, "op")
    path = parse_pointer(_field(operation, "path"))

    if op == "add":
        return _add(document, path, copy.deepcopy(_field(operation, "value")))
    if op == "remove":
        _remove(document, path)
        return document
    if op == "replace":
        value = copy.deepcopy(_field(operation, "value"))
        _resolve(document, path)
        if not path:
            return value
        _remove(document, path)
        return _add(document, path, value)
    if op == "move":
        source = parse_pointer(_field(operation, "from"))
        if source == path:
            _resolve(document, source)
            return document
        if path[: len(source)] == source:
            raise JsonPatchError("cannot move a location into its own child")
        value = _remove(document, source)
        return _add(document, path, value)
    if op == "copy":
        source = parse_pointer(_field(operation, "from"))
        return _add(document, path, copy.deepcopy(_resolve(document, source)))
    if op == "test":
        expected = _field(operation, "value")
        if not _json_equal(_resolve(document, path), expected):
            raise JsonPatchError(f"test failed at {operation['path']!r}")
        return document
    raise JsonPatchError(f"unknown operation: {op!r}")


def apply_patch(document: Any, patch: List[Mapping[str, Any]]) -> Any:
    """Apply ``patch`` atomically, returning a new document.

    The input document is left untouched whether or not the patch succeeds.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for operation in patch:
        working = _apply_operation(working, operation)
    return working
