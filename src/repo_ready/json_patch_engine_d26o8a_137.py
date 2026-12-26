"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON document and returns
the patched result.  The patch is atomic: operations run against a private
deep copy, so if any operation fails a :class:`JsonPatchError` is raised, every
earlier operation is rolled back by discarding that copy, and the caller's
document is never mutated.

:func:`parse_pointer` splits a pointer into unescaped reference tokens
(``~1`` becomes ``/`` and ``~0`` becomes ``~``) and :func:`resolve_pointer`
looks a pointer up in a document without modifying it.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import Any

_OPERATIONS = frozenset({"add", "remove", "replace", "move", "copy", "test"})
_APPEND = "-"


class JsonPatchError(ValueError):
    """Raised for a malformed patch or an operation that cannot be applied."""


class JsonPointerError(JsonPatchError):
    """Raised for a malformed pointer or one that does not resolve."""


def parse_pointer(pointer: str) -> list[str]:
    """Return the unescaped reference tokens of an RFC 6901 pointer."""
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer {pointer!r} must be empty or start with '/'")
    return [_unescape(token, pointer) for token in pointer[1:].split("/")]


def _unescape(token: str, pointer: str) -> str:
    index = token.find("~")
    while index != -1:
        if token[index + 1 : index + 2] not in ("0", "1"):
            raise JsonPointerError(f"invalid escape sequence in pointer {pointer!r}")
        index = token.find("~", index + 2)
    return token.replace("~1", "/").replace("~0", "~")


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` refers to inside ``document``."""
    value = document
    for token in parse_pointer(pointer):
        value = _child(value, token, pointer)
    return value


def _child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member {token!r} not found for pointer {pointer!r}")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(container, token, pointer, allow_end=False)]
    raise JsonPointerError(f"cannot traverse into a scalar for pointer {pointer!r}")


def _array_index(array: list[Any], token: str, pointer: str, *, allow_end: bool) -> int:
    """Validate an array reference token and return it as an index.

    With ``allow_end`` the token may also be ``-`` or ``len(array)``, which
    address the position just past the last element (used by ``add``).
    """
    if token == _APPEND:
        if allow_end:
            return len(array)
        raise JsonPointerError(f"'-' does not refer to an existing element in {pointer!r}")
    if not token.isascii() or not token.isdigit() or (len(token) > 1 and token[0] == "0"):
        raise JsonPointerError(f"invalid array index {token!r} in pointer {pointer!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPointerError(f"array index {index} out of range in pointer {pointer!r}")
    return index


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any]]) -> Any:
    """Apply ``patch`` to a copy of ``document`` and return the result.

    Either every operation succeeds or :class:`JsonPatchError` is raised and
    no change is visible; ``document`` itself is never modified.
    """
    if isinstance(patch, (str, bytes, Mapping)) or not isinstance(patch, Sequence):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for position, operation in enumerate(patch):
        try:
            working = _apply_operation(working, operation)
        except JsonPatchError as error:
            raise type(error)(f"operation {position} failed: {error}") from error
    return working


def _apply_operation(document: Any, operation: Mapping[str, Any]) -> Any:
    if not isinstance(operation, Mapping):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    if op not in _OPERATIONS:
        raise JsonPatchError(f"unknown op {op!r}")
    path = _member(operation, "path")
    tokens = parse_pointer(path)

    if op == "add":
        return _add(document, tokens, path, copy.deepcopy(_member(operation, "value")))
    if op == "remove":
        _remove(document, tokens, path)
        return document
    if op == "replace":
        value = copy.deepcopy(_member(operation, "value"))
        if not tokens:
            return value
        parent = resolve_pointer(document, _parent_pointer(path))
        _child(parent, tokens[-1], path)
        _set(parent, tokens[-1], path, value)
        return document
    if op == "test":
        if not _json_equal(resolve_pointer(document, path), _member(operation, "value")):
            raise JsonPatchError(f"test failed at {path!r}")
        return document

    source = _member(operation, "from")
    source_tokens = parse_pointer(source)
    value = resolve_pointer(document, source)
    if op == "copy":
        return _add(document, tokens, path, copy.deepcopy(value))
    if source_tokens == tokens:
        return document
    if source_tokens == tokens[: len(source_tokens)]:
        raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
    _remove(document, source_tokens, source)
    return _add(document, tokens, path, value)


def _member(operation: Mapping[str, Any], name: str) -> Any:
    if name not in operation:
        raise JsonPatchError(f"operation {operation.get('op')!r} is missing {name!r}")
    value = operation[name]
    if name in ("path", "from") and not isinstance(value, str):
        raise JsonPointerError(f"{name!r} must be a string")
    return value


def _parent_pointer(path: str) -> str:
    return path[: path.rfind("/")]


def _add(document: Any, tokens: list[str], path: str, value: Any) -> Any:
    if not tokens:
        return value
    parent = resolve_pointer(document, _parent_pointer(path))
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(parent, token, path, allow_end=True), value)
    else:
        raise JsonPointerError(f"parent of {path!r} is not an object or array")
    return document


def _remove(document: Any, tokens: list[str], path: str) -> None:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = resolve_pointer(document, _parent_pointer(path))
    token = tokens[-1]
    _child(parent, token, path)
    if isinstance(parent, dict):
        del parent[token]
    else:
        del parent[_array_index(parent, token, path, allow_end=False)]


def _set(parent: Any, token: str, path: str, value: Any) -> None:
    if isinstance(parent, dict):
        parent[token] = value
    else:
        parent[_array_index(parent, token, path, allow_end=False)] = value


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values, keeping booleans distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    return left == right
