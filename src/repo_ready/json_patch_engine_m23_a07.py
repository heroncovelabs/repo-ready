"""Apply RFC 6902 JSON Patch documents atomically.

Locations are RFC 6901 JSON Pointers.  A pointer is either ``""`` (the whole
document) or a sequence of ``/``-prefixed reference tokens in which ``~1``
stands for ``/`` and ``~0`` for ``~``; any other use of ``~`` is an error.
Array tokens must be ``0`` or ASCII digits without a leading zero.  ``-``
(the position after the last element) is only meaningful as the destination of
``add``, ``move`` and ``copy``.

:func:`apply_patch` works on a private copy of the document, so a failing
operation discards every earlier change and the caller's document and patch
are never mutated.  Removing the whole document is rejected because there
would be no document left to return.

Only the Python standard library is used; results are fully deterministic.
"""

import copy
from collections.abc import Mapping

__all__ = [
    "JsonPatchError",
    "JsonPatchTestError",
    "JsonPointerError",
    "apply_patch",
    "parse_pointer",
    "resolve_pointer",
]


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or cannot be applied."""


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer is invalid or does not resolve."""


class JsonPatchTestError(JsonPatchError):
    """Raised when a ``test`` operation does not match."""


def parse_pointer(pointer: str) -> list[str]:
    """Split ``pointer`` into unescaped reference tokens.

    Raises:
        JsonPointerError: ``pointer`` is not a string, does not start with
            ``/`` (unless empty) or contains an invalid ``~`` escape.
    """
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if not pointer:
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    return [_unescape(token, pointer) for token in pointer[1:].split("/")]


def _unescape(token: str, pointer: str) -> str:
    """Decode the ``~1`` and ``~0`` escapes of one reference token."""
    first, *rest = token.split("~")
    parts = [first]
    for part in rest:
        if not part.startswith(("0", "1")):
            raise JsonPointerError(f"invalid '~' escape in pointer: {pointer!r}")
        parts.append(("~" if part[0] == "0" else "/") + part[1:])
    return "".join(parts)


def _index(token: str, length: int, *, insert: bool = False) -> int:
    """Return the array index named by ``token`` for an array of ``length``.

    With ``insert`` the index may equal ``length`` and ``-`` is accepted.
    """
    if token == "-":
        if insert:
            return length
        raise JsonPointerError("array index '-' refers to a nonexistent element")
    if not (token.isascii() and token.isdigit()) or (len(token) > 1 and token[0] == "0"):
        raise JsonPointerError(f"invalid array index: {token!r}")
    limit = length if insert else length - 1
    # Compare digit counts first so that huge tokens are never converted.
    if len(token) > len(str(length)) or int(token) > limit:
        raise JsonPointerError(f"array index out of range: {token}")
    return int(token)


def _child(container: object, token: str) -> object:
    """Return the existing member or element of ``container`` named ``token``."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member not found: {token!r}")
        return container[token]
    if isinstance(container, list):
        return container[_index(token, len(container))]
    raise JsonPointerError(f"cannot look up {token!r} in a {type(container).__name__}")


def _get(document: object, tokens: list[str]) -> object:
    for token in tokens:
        document = _child(document, token)
    return document


def resolve_pointer(document: object, pointer: str) -> object:
    """Return the value in ``document`` referenced by ``pointer``.

    The value itself is returned, not a copy; ``document`` is not modified.

    Raises:
        JsonPointerError: ``pointer`` is invalid or does not resolve.
    """
    return _get(document, parse_pointer(pointer))


def _clone(value: object) -> object:
    """Deep copy ``value``, giving every dict and list position its own object.

    Unlike :func:`copy.deepcopy`, shared containers do not stay shared, so
    editing one location can never change another.
    """
    if isinstance(value, dict):
        return {key: _clone(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone(item) for item in value]
    return copy.deepcopy(value)


def _equal(left: object, right: object) -> bool:
    """Compare two values as JSON values (RFC 6902 section 4.6)."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_equal(left[key], right[key]) for key in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_equal, left, right))
    return type(left) is type(right) and left == right


def _add(document: object, tokens: list[str], value: object) -> object:
    """Add ``value`` at ``tokens`` and return the resulting document."""
    if not tokens:
        return value
    parent = _get(document, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    elif isinstance(parent, list):
        parent.insert(_index(token, len(parent), insert=True), value)
    else:
        raise JsonPointerError(f"cannot add {token!r} to a {type(parent).__name__}")
    return document


def _remove(document: object, tokens: list[str]) -> object:
    """Remove the value at ``tokens`` from ``document`` and return that value."""
    if not tokens:
        raise JsonPatchError("cannot remove the whole document")
    parent = _get(document, tokens[:-1])
    token = tokens[-1]
    value = _child(parent, token)
    del parent[token if isinstance(parent, dict) else int(token)]
    return value


def _replace(document: object, tokens: list[str], value: object) -> object:
    """Replace the existing value at ``tokens`` and return the document."""
    if not tokens:
        return value
    parent = _get(document, tokens[:-1])
    token = tokens[-1]
    _child(parent, token)
    parent[token if isinstance(parent, dict) else int(token)] = value
    return document


def _member(operation: Mapping, name: str) -> object:
    if name not in operation:
        raise JsonPatchError(f"missing {name!r} member")
    return operation[name]


def _apply_operation(document: object, operation: object) -> object:
    """Apply one operation to the private ``document`` and return the result."""
    if not isinstance(operation, Mapping):
        raise JsonPatchError(f"operation must be an object, got {type(operation).__name__}")
    op = _member(operation, "op")
    if op not in ("add", "remove", "replace", "move", "copy", "test"):
        raise JsonPatchError(f"unknown op: {op!r}")
    tokens = parse_pointer(_member(operation, "path"))

    if op == "add":
        return _add(document, tokens, _clone(_member(operation, "value")))
    if op == "remove":
        _remove(document, tokens)
        return document
    if op == "replace":
        return _replace(document, tokens, _clone(_member(operation, "value")))
    if op == "test":
        if not _equal(_get(document, tokens), _member(operation, "value")):
            raise JsonPatchTestError(f"test failed at {operation['path']!r}")
        return document

    source = parse_pointer(_member(operation, "from"))
    if op == "copy":
        return _add(document, tokens, _clone(_get(document, source)))
    if len(source) < len(tokens) and tokens[: len(source)] == source:
        raise JsonPatchError("cannot move a location into its own descendant")
    if source == tokens:
        _get(document, source)
        return document
    value = _remove(document, source)
    return _add(document, tokens, value)


def apply_patch(document: object, patch: list) -> object:
    """Apply ``patch`` to a copy of ``document`` and return the patched copy.

    Operations run in order, each seeing the result of the previous ones.
    Either all of them succeed or an error is raised and no change is visible.
    Members an operation does not use are ignored.

    Args:
        document: A JSON value made of dicts, lists and scalars.
        patch: A list of RFC 6902 operation objects.

    Raises:
        JsonPatchError: ``patch`` or an operation is malformed, or a move or
            removal is not allowed.
        JsonPointerError: A pointer is invalid, an array index is invalid or
            a referenced location or parent does not exist.
        JsonPatchTestError: A ``test`` operation does not match.

    Errors from an operation start with its 0-based position in ``patch``.
    """
    if not isinstance(patch, list):
        raise JsonPatchError(f"patch must be a list, got {type(patch).__name__}")
    result = _clone(document)
    for position, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise type(exc)(f"operation {position}: {exc}") from exc
    return result
