"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON document made of
dicts, lists and scalars.  The patch is atomic: operations run against a deep
copy of the document, and if any operation fails the copy is discarded and a
:class:`JsonPatchError` is raised, so no partial result is ever observable.
The caller's document and patch are never mutated, and values taken from the
patch are copied so the result never aliases the caller's objects.

Pointers are parsed by :func:`parse_pointer`: ``""`` addresses the whole
document, every other pointer must start with ``/``, and ``~1`` and ``~0``
unescape to ``/`` and ``~`` (any other ``~`` sequence is rejected).  Array
indices must be ``0`` or a decimal without leading zeros; ``-`` (the end of
the array) is only accepted as the target of ``add``, ``move`` and ``copy``.

Only the Python standard library is used.
"""

import copy
import re
from typing import Any

__all__ = [
    "JsonPatchError",
    "JsonPointerError",
    "apply_patch",
    "parse_pointer",
    "resolve_pointer",
]

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_ESCAPE_RE = re.compile(r"~(?![01])")
_REQUIRED_MEMBERS = {
    "add": ("path", "value"),
    "remove": ("path",),
    "replace": ("path", "value"),
    "move": ("from", "path"),
    "copy": ("from", "path"),
    "test": ("path", "value"),
}


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or an operation cannot be applied."""


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer is malformed or does not resolve."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer {pointer!r} must be empty or start with '/'")
    if _ESCAPE_RE.search(pointer):
        raise JsonPointerError(f"pointer {pointer!r} contains an invalid '~' escape")
    return [token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")]


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` in ``document`` without modifying it."""
    return _get(document, parse_pointer(pointer), pointer)


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Return the result of applying ``patch`` to ``document`` atomically."""
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise type(exc)(f"operation {index}: {exc}") from None
    return result


def _apply_operation(document: Any, operation: Any) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    if op not in _REQUIRED_MEMBERS:
        raise JsonPatchError(f"unknown op {op!r}")
    for member in _REQUIRED_MEMBERS[op]:
        if member not in operation:
            raise JsonPatchError(f"{op} requires member {member!r}")
    path = operation["path"]
    tokens = parse_pointer(path)

    if op == "add":
        return _add(document, tokens, copy.deepcopy(operation["value"]), path)
    if op == "remove":
        _remove(document, tokens, path)
        return document
    if op == "replace":
        return _replace(document, tokens, copy.deepcopy(operation["value"]), path)
    if op == "test":
        actual = _get(document, tokens, path)
        if not _json_equal(actual, operation["value"]):
            raise JsonPatchError(f"test failed at {path!r}")
        return document

    source = operation["from"]
    source_tokens = parse_pointer(source)
    value = _get(document, source_tokens, source)
    if op == "copy":
        return _add(document, tokens, copy.deepcopy(value), path)
    if tokens == source_tokens:
        return document
    if tokens[: len(source_tokens)] == source_tokens:
        raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
    _remove(document, source_tokens, source)
    return _add(document, tokens, value, path)


def _get(document: Any, tokens: list[str], pointer: str) -> Any:
    current = document
    for token in tokens:
        if isinstance(current, dict):
            if token not in current:
                raise JsonPointerError(f"pointer {pointer!r}: member {token!r} not found")
            current = current[token]
        elif isinstance(current, list):
            current = current[_array_index(current, token, pointer, allow_end=False)]
        else:
            raise JsonPointerError(f"pointer {pointer!r}: cannot traverse into a scalar")
    return current


def _parent(document: Any, tokens: list[str], pointer: str) -> Any:
    try:
        parent = _get(document, tokens[:-1], pointer)
    except JsonPointerError:
        raise JsonPointerError(f"pointer {pointer!r}: parent does not exist") from None
    if not isinstance(parent, (dict, list)):
        raise JsonPointerError(f"pointer {pointer!r}: parent is not a container")
    return parent


def _array_index(array: list[Any], token: str, pointer: str, *, allow_end: bool) -> int:
    if token == "-" and allow_end:
        return len(array)
    if not _INDEX_RE.fullmatch(token):
        raise JsonPointerError(f"pointer {pointer!r}: invalid array index {token!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPointerError(f"pointer {pointer!r}: array index {index} out of range")
    return index


def _add(document: Any, tokens: list[str], value: Any, pointer: str) -> Any:
    if not tokens:
        return value
    parent = _parent(document, tokens, pointer)
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    else:
        parent.insert(_array_index(parent, token, pointer, allow_end=True), value)
    return document


def _replace(document: Any, tokens: list[str], value: Any, pointer: str) -> Any:
    _get(document, tokens, pointer)
    if not tokens:
        return value
    parent = _parent(document, tokens, pointer)
    token = tokens[-1]
    parent[token if isinstance(parent, dict) else int(token)] = value
    return document


def _remove(document: Any, tokens: list[str], pointer: str) -> None:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _parent(document, tokens, pointer)
    token = tokens[-1]
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPointerError(f"pointer {pointer!r}: member {token!r} not found")
        del parent[token]
    else:
        del parent[_array_index(parent, token, pointer, allow_end=False)]


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values, treating booleans as distinct from numbers."""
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
