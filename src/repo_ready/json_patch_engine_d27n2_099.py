"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON document and returns
the patched result.  The caller's document is never mutated: the patch runs
against a deep copy, so a failure in any operation leaves no partial changes
behind (atomic rollback) and raises :class:`JsonPatchError`.

JSON Pointers are parsed by :func:`parse_pointer`.  The empty string refers to
the whole document; any other pointer must start with ``/``.  Reference
tokens are unescaped with ``~1`` -> ``/`` and then ``~0`` -> ``~``; any other
``~`` sequence is rejected.  Array indices must be ``0`` or a decimal number
without leading zeros, and the ``-`` token (past the end) is accepted only as
the target of ``add``, ``move`` or ``copy``.

Only the Python standard library is used.
"""

import copy
import re
from typing import Any

OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")

_INVALID_ESCAPE = re.compile(r"~(?![01])")


class JsonPatchError(ValueError):
    """Raised when a pointer or patch operation is invalid or cannot apply."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 JSON Pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must start with '/'")
    tokens = []
    for raw in pointer[1:].split("/"):
        if _INVALID_ESCAPE.search(raw):
            raise JsonPatchError(f"pointer {pointer!r} has an invalid '~' escape")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` refers to in ``document``."""
    value = document
    for token in parse_pointer(pointer):
        value = _child(value, token, pointer)
    return value


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Apply ``patch`` to a copy of ``document`` and return the result.

    Either every operation succeeds or :class:`JsonPatchError` is raised and
    ``document`` is left exactly as it was.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index}: {exc}") from None
    return result


def _apply_operation(document: Any, operation: Any) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    if op not in OPERATIONS:
        raise JsonPatchError(f"unknown op {op!r}")
    path = _member(operation, "path")
    tokens = parse_pointer(path)

    if op == "add":
        return _add(document, tokens, copy.deepcopy(_member(operation, "value")), path)
    if op == "remove":
        _remove(document, tokens, path)
        return document
    if op == "replace":
        value = copy.deepcopy(_member(operation, "value"))
        if not tokens:
            return value
        _remove(document, tokens, path)
        return _add(document, tokens, value, path)
    if op == "test":
        expected = _member(operation, "value")
        actual = _get(document, tokens, path)
        if not _json_equal(actual, expected):
            raise JsonPatchError(f"test failed at {path!r}")
        return document

    from_path = _member(operation, "from")
    from_tokens = parse_pointer(from_path)
    if op == "copy":
        value = copy.deepcopy(_get(document, from_tokens, from_path))
        return _add(document, tokens, value, path)
    # move
    if from_tokens == tokens:
        _get(document, from_tokens, from_path)
        return document
    if tokens[: len(from_tokens)] == from_tokens:
        raise JsonPatchError(f"cannot move {from_path!r} into its own descendant {path!r}")
    value = _remove(document, from_tokens, from_path)
    return _add(document, tokens, value, path)


def _member(operation: dict[str, Any], name: str) -> Any:
    if name not in operation:
        raise JsonPatchError(f"{operation.get('op')!r} operation is missing {name!r}")
    if name in ("path", "from") and not isinstance(operation[name], str):
        raise JsonPatchError(f"{name!r} must be a string")
    return operation[name]


def _child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} not found at {pointer!r}")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(container, token, pointer, allow_end=False)]
    raise JsonPatchError(f"cannot traverse into a scalar at {pointer!r}")


def _array_index(array: list[Any], token: str, pointer: str, allow_end: bool) -> int:
    if token == "-":
        if allow_end:
            return len(array)
        raise JsonPatchError(f"'-' index is not allowed at {pointer!r}")
    if not token.isdecimal() or not token.isascii() or (len(token) > 1 and token[0] == "0"):
        raise JsonPatchError(f"invalid array index {token!r} at {pointer!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range at {pointer!r}")
    return index


def _get(document: Any, tokens: list[str], pointer: str) -> Any:
    value = document
    for token in tokens:
        value = _child(value, token, pointer)
    return value


def _parent(document: Any, tokens: list[str], pointer: str) -> Any:
    try:
        return _get(document, tokens[:-1], pointer)
    except JsonPatchError as exc:
        raise JsonPatchError(f"parent of {pointer!r} does not exist: {exc}") from None


def _add(document: Any, tokens: list[str], value: Any, pointer: str) -> Any:
    if not tokens:
        return value
    parent = _parent(document, tokens, pointer)
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(parent, token, pointer, allow_end=True), value)
    else:
        raise JsonPatchError(f"parent of {pointer!r} is not a container")
    return document


def _remove(document: Any, tokens: list[str], pointer: str) -> Any:
    """Remove the value at ``tokens`` in place and return it."""
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _parent(document, tokens, pointer)
    token = tokens[-1]
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"member {token!r} not found at {pointer!r}")
        return parent.pop(token)
    if isinstance(parent, list):
        return parent.pop(_array_index(parent, token, pointer, allow_end=False))
    raise JsonPatchError(f"parent of {pointer!r} is not a container")


def _json_equal(left: Any, right: Any) -> bool:
    """Compare values with JSON semantics (booleans are not numbers)."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    return type(left) is type(right) and left == right
