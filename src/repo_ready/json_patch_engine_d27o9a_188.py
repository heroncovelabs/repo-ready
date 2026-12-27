"""Apply RFC 6902 JSON Patch documents with atomic rollback.

JSON Pointers follow RFC 6901: ``~1`` decodes to ``/`` and ``~0`` decodes to
``~`` (in that order), and any other ``~`` escape is rejected.  Array indices
must be canonical non-negative integers without leading zeros; ``-`` is only
valid as the append position of ``add``.

:func:`apply_patch` never mutates its arguments.  It works on a deep copy of
the document and returns the patched copy, so a failure in any operation
leaves the caller's document untouched (atomic rollback).
"""

import copy
import re
from typing import Any

__all__ = ["JsonPatchError", "parse_pointer", "resolve_pointer", "apply_patch"]

_OPS = ("add", "remove", "replace", "move", "copy", "test")
_INDEX_RE = re.compile(r"0|[1-9][0-9]*")


class JsonPatchError(Exception):
    """Raised when a pointer is malformed or a patch operation cannot apply."""


def _unescape(token: str) -> str:
    if re.search(r"~(?![01])", token):
        raise JsonPatchError(f"invalid escape in pointer token {token!r}")
    return token.replace("~1", "/").replace("~0", "~")


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError("pointer must be a string")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer must be empty or start with '/': {pointer!r}")
    return [_unescape(token) for token in pointer[1:].split("/")]


def _list_index(token: str, length: int, allow_end: bool = False) -> int:
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r}")
    index = int(token)
    limit = length if allow_end else length - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range")
    return index


def _child(container: Any, token: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} does not exist")
        return container[token]
    if isinstance(container, list):
        return container[_list_index(token, len(container))]
    raise JsonPatchError(f"cannot traverse into scalar at {token!r}")


def _lookup(document: Any, tokens: list[str]) -> Any:
    current = document
    for token in tokens:
        current = _child(current, token)
    return current


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value that ``pointer`` designates inside ``document``."""
    return _lookup(document, parse_pointer(pointer))


def _json_equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    if type(a) is not type(b):
        return False
    return a == b


def _add(document: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _lookup(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        if key == "-":
            parent.append(value)
        else:
            parent.insert(_list_index(key, len(parent), allow_end=True), value)
    else:
        raise JsonPatchError(f"cannot add into scalar at {key!r}")
    return document


def _remove(document: Any, tokens: list[str]) -> Any:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _lookup(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"member {key!r} does not exist")
        del parent[key]
    elif isinstance(parent, list):
        del parent[_list_index(key, len(parent))]
    else:
        raise JsonPatchError(f"cannot remove from scalar at {key!r}")
    return document


def _replace(document: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _lookup(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"member {key!r} does not exist")
        parent[key] = value
    elif isinstance(parent, list):
        parent[_list_index(key, len(parent))] = value
    else:
        raise JsonPatchError(f"cannot replace in scalar at {key!r}")
    return document


def _apply_operation(document: Any, operation: Any) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("operation must be an object")
    name = operation.get("op")
    if name not in _OPS:
        raise JsonPatchError(f"unknown operation {name!r}")
    tokens = parse_pointer(operation.get("path"))

    if name in ("add", "replace", "test"):
        if "value" not in operation:
            raise JsonPatchError(f"{name} requires a 'value'")
        value = copy.deepcopy(operation["value"])
        if name == "add":
            return _add(document, tokens, value)
        if name == "replace":
            return _replace(document, tokens, value)
        if not _json_equal(_lookup(document, tokens), value):
            raise JsonPatchError("test operation failed")
        return document

    if name == "remove":
        return _remove(document, tokens)
    if "from" not in operation:
        raise JsonPatchError(f"{name} requires a 'from'")
    source = parse_pointer(operation["from"])
    if name == "copy":
        return _add(document, tokens, copy.deepcopy(_lookup(document, source)))
    # move
    if len(tokens) > len(source) and tokens[: len(source)] == source:
        raise JsonPatchError("cannot move a location into its own descendant")
    value = _lookup(document, source)
    document = _remove(document, source)
    return _add(document, tokens, value)


def apply_patch(document: Any, patch: list) -> Any:
    """Apply RFC 6902 ``patch`` to a copy of ``document`` and return the result.

    Raises :class:`JsonPatchError` if any operation fails; the caller's
    ``document`` and ``patch`` are never modified.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index}: {exc}") from exc
    return result
