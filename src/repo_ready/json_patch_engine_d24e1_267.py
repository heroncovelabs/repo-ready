"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer handling.

:func:`apply_patch` never mutates its inputs.  It works on a deep copy of the
document and returns the patched copy only when every operation succeeds.  If
any operation fails, a :class:`JsonPatchError` subclass is raised and the
caller's document is left untouched (atomic rollback).

Pointers
--------
``parse_pointer`` splits an RFC 6901 pointer into reference tokens, unescaping
``~1`` to ``/`` and ``~0`` to ``~``.  Any other ``~`` sequence is rejected.
Array indices must be ``0`` or a decimal number without leading zeros; ``-``
is only valid where an operation appends (``add``).

Operations
----------
``add``, ``remove``, ``replace``, ``move``, ``copy`` and ``test`` follow RFC
6902.  Additionally, a ``move`` whose target lies inside its own source
(``/a`` to ``/a/b``) is rejected.
"""

import copy
import re
from typing import Any, List

__all__ = [
    "JsonPatchError",
    "JsonPointerError",
    "JsonPatchTestError",
    "parse_pointer",
    "resolve_pointer",
    "apply_patch",
]

_ARRAY_INDEX = re.compile(r"(0|[1-9][0-9]*)")
_OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")


class JsonPatchError(Exception):
    """Base error for invalid patches and pointers."""


class JsonPointerError(JsonPatchError):
    """A JSON Pointer is malformed or does not resolve to a location."""


class JsonPatchTestError(JsonPatchError):
    """A ``test`` operation found a value that differs from the expected one."""


def _unescape_token(token: str) -> str:
    if re.search(r"~(?![01])", token):
        raise JsonPointerError(f"invalid escape sequence in pointer token {token!r}")
    return token.replace("~1", "/").replace("~0", "~")


def parse_pointer(pointer: Any) -> List[str]:
    """Return the unescaped reference tokens of an RFC 6901 JSON Pointer."""
    if not isinstance(pointer, str):
        raise JsonPointerError("JSON Pointer must be a string")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"JSON Pointer must start with '/': {pointer!r}")
    return [_unescape_token(token) for token in pointer[1:].split("/")]


def _child(container: Any, token: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member {token!r} does not exist")
        return container[token]
    if isinstance(container, list):
        return container[_list_index(token, len(container), allow_end=False)]
    raise JsonPointerError(f"cannot traverse into a scalar at {token!r}")


def _list_index(token: str, length: int, allow_end: bool) -> int:
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r}")
    index = int(token)
    limit = length + 1 if allow_end else length
    if index >= limit:
        raise JsonPointerError(f"array index {index} is out of range")
    return index


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value that ``pointer`` addresses inside ``document``."""
    value = document
    for token in parse_pointer(pointer):
        value = _child(value, token)
    return value


def _parent_and_key(document: Any, tokens: List[str]) -> tuple:
    if not tokens:
        raise JsonPointerError("the document root has no parent location")
    parent = document
    for token in tokens[:-1]:
        parent = _child(parent, token)
    return parent, tokens[-1]


def _add(document: Any, tokens: List[str], value: Any) -> Any:
    if not tokens:
        return value
    parent, key = _parent_and_key(document, tokens)
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        if key == "-":
            parent.append(value)
        else:
            parent.insert(_list_index(key, len(parent), allow_end=True), value)
    else:
        raise JsonPointerError("parent of add target is a scalar")
    return document


def _remove(document: Any, tokens: List[str]) -> Any:
    parent, key = _parent_and_key(document, tokens)
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPointerError(f"member {key!r} does not exist")
        del parent[key]
    elif isinstance(parent, list):
        del parent[_list_index(key, len(parent), allow_end=False)]
    else:
        raise JsonPointerError("parent of remove target is a scalar")
    return document


def _replace(document: Any, tokens: List[str], value: Any) -> Any:
    if not tokens:
        return value
    parent, key = _parent_and_key(document, tokens)
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPointerError(f"member {key!r} does not exist")
        parent[key] = value
    elif isinstance(parent, list):
        parent[_list_index(key, len(parent), allow_end=False)] = value
    else:
        raise JsonPointerError("parent of replace target is a scalar")
    return document


def _json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[k], right[k]) for k in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    return left == right


def _apply_operation(document: Any, operation: Any) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("each patch operation must be an object")
    kind = operation.get("op")
    if kind not in _OPERATIONS:
        raise JsonPatchError(f"unsupported patch operation {kind!r}")
    if "path" not in operation:
        raise JsonPatchError(f"{kind} operation requires 'path'")
    tokens = parse_pointer(operation["path"])

    if kind in ("add", "replace", "test"):
        if "value" not in operation:
            raise JsonPatchError(f"{kind} operation requires 'value'")
        value = copy.deepcopy(operation["value"])

    if kind == "add":
        return _add(document, tokens, value)
    if kind == "replace":
        return _replace(document, tokens, value)
    if kind == "test":
        if not _json_equal(resolve_pointer(document, operation["path"]), value):
            raise JsonPatchTestError(f"test failed at {operation['path']!r}")
        return document

    if kind == "remove":
        return _remove(document, tokens)
    if "from" not in operation:
        raise JsonPatchError(f"{kind} operation requires 'from'")
    source = parse_pointer(operation["from"])
    if kind == "copy":
        copied = copy.deepcopy(resolve_pointer(document, operation["from"]))
        return _add(document, tokens, copied)
    # move
    if len(tokens) > len(source) and tokens[: len(source)] == source:
        raise JsonPointerError("cannot move a location into its own descendant")
    moved = resolve_pointer(document, operation["from"])
    document = _remove(document, source)
    return _add(document, tokens, moved)


def apply_patch(document: Any, patch: Any) -> Any:
    """Apply an RFC 6902 patch to a deep copy of ``document`` and return it.

    The inputs are never modified.  Any failure raises a
    :class:`JsonPatchError` subclass and no partial result is returned.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for operation in patch:
        result = _apply_operation(result, operation)
    return result
