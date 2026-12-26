"""Apply RFC 6902 JSON Patch documents addressed by RFC 6901 JSON Pointers.

Pointers
--------
A pointer is either ``""`` (the whole document) or a sequence of
``/``-prefixed reference tokens.  Inside a token ``~1`` decodes to ``/`` and
``~0`` decodes to ``~``; any other use of ``~`` is rejected.  Array tokens
must be ``0`` or a decimal number without leading zeros; ``-`` names the
position after the last element and is accepted only as an ``add`` target.

Patches
-------
:func:`apply_patch` supports ``add``, ``remove``, ``replace``, ``move``,
``copy`` and ``test``.  Operations run against a deep copy of the input, so
the caller's document is never mutated.  The patch is atomic: if any
operation fails, :class:`JsonPatchError` is raised and the working copy is
discarded, leaving no partial result behind.

``test`` compares with JSON semantics: ``true`` is not equal to ``1`` and
object member order is irrelevant.  ``move`` rejects a ``from`` location
that is a proper prefix of ``path``, since a value cannot be moved into one
of its own descendants.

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

_OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")
_INVALID_ESCAPE = re.compile(r"~(?![01])")


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or an operation cannot be applied."""


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer is malformed or does not resolve."""


def parse_pointer(pointer: str) -> list[str]:
    """Split ``pointer`` into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer {pointer!r} must be empty or start with '/'")
    tokens = []
    for raw in pointer[1:].split("/"):
        if _INVALID_ESCAPE.search(raw):
            raise JsonPointerError(f"invalid escape in pointer {pointer!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` references inside ``document``.

    The document is only read; the returned value is the live object, so
    callers that intend to modify it should copy it first.
    """
    return _resolve(document, parse_pointer(pointer), pointer)


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Return the result of applying ``patch`` to a copy of ``document``."""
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
        parent, key = _parent(document, tokens, path)
        if isinstance(parent, list):
            parent[_array_index(parent, key, path)] = value
        elif key in parent:
            parent[key] = value
        else:
            raise JsonPointerError(f"member {key!r} not found for {path!r}")
        return document
    if op == "test":
        expected = _member(operation, "value")
        if not _json_equal(_resolve(document, tokens, path), expected):
            raise JsonPatchError(f"test failed at {path!r}")
        return document

    source = _member(operation, "from")
    source_tokens = parse_pointer(source)
    if op == "move":
        if source_tokens == tokens:
            _resolve(document, tokens, path)
            return document
        if tokens[: len(source_tokens)] == source_tokens:
            raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
        value = _remove(document, source_tokens, source)
        return _add(document, tokens, path, value)
    value = copy.deepcopy(_resolve(document, source_tokens, source))
    return _add(document, tokens, path, value)


def _member(operation: dict[str, Any], name: str) -> Any:
    if name not in operation:
        raise JsonPatchError(f"{operation['op']!r} operation requires {name!r}")
    value = operation[name]
    if name in ("path", "from") and not isinstance(value, str):
        raise JsonPointerError(f"{name!r} must be a string")
    return value


def _add(document: Any, tokens: list[str], path: str, value: Any) -> Any:
    if not tokens:
        return value
    parent, key = _parent(document, tokens, path)
    if isinstance(parent, list):
        if key == "-":
            parent.append(value)
        else:
            parent.insert(_array_index(parent, key, path, allow_end=True), value)
    else:
        parent[key] = value
    return document


def _remove(document: Any, tokens: list[str], path: str) -> Any:
    """Remove the target in place and return the removed value."""
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent, key = _parent(document, tokens, path)
    if isinstance(parent, list):
        return parent.pop(_array_index(parent, key, path))
    if key not in parent:
        raise JsonPointerError(f"member {key!r} not found for {path!r}")
    return parent.pop(key)


def _parent(document: Any, tokens: list[str], path: str) -> tuple[Any, str]:
    parent = _resolve(document, tokens[:-1], path)
    if not isinstance(parent, (dict, list)):
        raise JsonPointerError(f"parent of {path!r} is not an object or array")
    return parent, tokens[-1]


def _resolve(document: Any, tokens: list[str], pointer: str) -> Any:
    current = document
    for token in tokens:
        if isinstance(current, dict):
            if token not in current:
                raise JsonPointerError(f"member {token!r} not found for {pointer!r}")
            current = current[token]
        elif isinstance(current, list):
            current = current[_array_index(current, token, pointer)]
        else:
            raise JsonPointerError(f"cannot traverse into a scalar for {pointer!r}")
    return current


def _array_index(array: list[Any], token: str, pointer: str, allow_end: bool = False) -> int:
    if not token.isascii() or not token.isdigit() or (len(token) > 1 and token[0] == "0"):
        raise JsonPointerError(f"invalid array index {token!r} in {pointer!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPointerError(f"array index {index} out of range in {pointer!r}")
    return index


def _json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    return type(left) is type(right) and left == right
