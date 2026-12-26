"""Apply RFC 6902 JSON Patch documents atomically, using RFC 6901 pointers.

:func:`apply_patch` works on a private copy of the target document and returns
that copy only when every operation succeeds.  The caller's document and patch
are never mutated, so a failing operation (including a failed ``test``) leaves
no partial result behind.

Pointer rules
-------------
A pointer is either ``""`` (the whole document) or a sequence of tokens each
introduced by ``/``.  Within a token ``~1`` stands for ``/`` and ``~0`` for
``~``; any other use of ``~`` is an error.  An array index is ``0`` or ASCII
digits without a leading zero.  ``-`` names the position after the last element
and is only usable as the destination of ``add``, ``move`` or ``copy``.

Operation rules
---------------
``add`` and ``replace`` may target the whole document; ``remove`` may not,
because no JSON value would remain.  ``move`` rejects a ``from`` that is a
proper prefix of ``path``.  ``test`` compares by JSON type, so ``true`` never
equals ``1`` while ``1`` equals ``1.0``.  Unknown operation members are ignored.

Only the Python standard library is used; results are fully deterministic.
"""

import copy
import re
from typing import Any

__all__ = [
    "JsonPatchError",
    "JsonPatchTestFailed",
    "JsonPointerError",
    "apply_patch",
    "parse_pointer",
    "resolve_pointer",
    "unescape_token",
]

_BAD_ESCAPE = re.compile(r"~(?![01])")
_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or cannot be applied."""


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer is malformed or does not resolve."""


class JsonPatchTestFailed(JsonPatchError):
    """Raised when a ``test`` operation does not match."""


def unescape_token(token: str) -> str:
    """Decode one RFC 6901 reference token.

    Raises :class:`JsonPointerError` when ``~`` is not followed by ``0`` or ``1``.
    """
    if _BAD_ESCAPE.search(token):
        raise JsonPointerError(f"invalid escape in pointer token {token!r}")
    # ``~1`` must be decoded first so that ``~01`` yields ``~1``, not ``/``.
    return token.replace("~1", "/").replace("~0", "~")


def parse_pointer(pointer: str) -> list[str]:
    """Split ``pointer`` into decoded reference tokens.

    Raises :class:`JsonPointerError` when ``pointer`` is not a string, is
    non-empty without a leading ``/`` or contains an invalid escape.
    """
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if not pointer:
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    return [unescape_token(token) for token in pointer[1:].split("/")]


def _array_index(token: str, length: int, *, inserting: bool = False) -> int:
    """Return the list index named by ``token`` for an array of ``length``.

    With ``inserting`` true, ``-`` and ``length`` itself are also valid.
    """
    if token == "-":
        if inserting:
            return length
        raise JsonPointerError("'-' does not refer to an existing array element")
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r}")
    limit = length if inserting else length - 1
    # Compare digit counts first: int() refuses extremely long digit strings.
    if len(token) > len(str(length)) or int(token) > limit:
        raise JsonPointerError(f"array index {token} is out of range for length {length}")
    return int(token)


def _child_key(container: Any, token: str) -> str | int:
    """Return the key or index of the existing child ``token`` of ``container``."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member {token!r} does not exist")
        return token
    if isinstance(container, list):
        return _array_index(token, len(container))
    raise JsonPointerError(f"cannot look up {token!r} in a {type(container).__name__}")


def _walk(document: Any, tokens: list[str]) -> Any:
    """Return the value reached by following ``tokens`` from ``document``."""
    for token in tokens:
        document = document[_child_key(document, token)]
    return document


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value in ``document`` referenced by ``pointer``.

    The document is not mutated; the returned value is not a copy.  Raises
    :class:`JsonPointerError` when the pointer is malformed or does not resolve.
    """
    return _walk(document, parse_pointer(pointer))


def _clone(value: Any) -> Any:
    """Deep copy ``value`` without preserving aliasing between containers.

    :func:`copy.deepcopy` would keep two references to one object shared, so an
    operation on one location would silently change the other.
    """
    if isinstance(value, dict):
        return {key: _clone(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone(item) for item in value]
    return copy.deepcopy(value)


def _json_equal(left: Any, right: Any) -> bool:
    """Compare two values using the equality rules of RFC 6902 section 4.6."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(value, right[key]) for key, value in left.items()
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    return left == right


def _add(document: Any, tokens: list[str], value: Any) -> Any:
    """Add ``value`` at ``tokens`` and return the (possibly new) document."""
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(token, len(parent), inserting=True), value)
    else:
        raise JsonPointerError(f"cannot add {token!r} to a {type(parent).__name__}")
    return document


def _remove(document: Any, tokens: list[str]) -> Any:
    """Remove and return the value at ``tokens``, which must not be the root."""
    if not tokens:
        raise JsonPatchError("cannot remove the whole document")
    parent = _walk(document, tokens[:-1])
    return parent.pop(_child_key(parent, tokens[-1]))


def _replace(document: Any, tokens: list[str], value: Any) -> Any:
    """Replace the existing value at ``tokens`` and return the document."""
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    parent[_child_key(parent, tokens[-1])] = value
    return document


def _member(operation: dict, name: str) -> Any:
    if name not in operation:
        raise JsonPatchError(f"missing {name!r} member")
    return operation[name]


def _apply_operation(document: Any, operation: Any) -> Any:
    """Apply one operation to ``document`` and return the resulting document."""
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation must be an object, got {type(operation).__name__}")
    op = _member(operation, "op")
    if op not in ("add", "remove", "replace", "move", "copy", "test"):
        raise JsonPatchError(f"unknown op {op!r}")
    path = _member(operation, "path")
    tokens = parse_pointer(path)

    if op == "remove":
        _remove(document, tokens)
        return document
    if op in ("add", "replace"):
        value = _clone(_member(operation, "value"))
        apply = _add if op == "add" else _replace
        return apply(document, tokens, value)
    if op == "test":
        expected = _member(operation, "value")
        if not _json_equal(_walk(document, tokens), expected):
            raise JsonPatchTestFailed(f"test failed at {path!r}")
        return document

    source = parse_pointer(_member(operation, "from"))
    value = _walk(document, source)
    if op == "copy":
        return _add(document, tokens, _clone(value))
    if source == tokens:
        return document
    if tokens[: len(source)] == source:
        raise JsonPatchError(f"cannot move {operation['from']!r} into its descendant {path!r}")
    _remove(document, source)
    return _add(document, tokens, value)


def apply_patch(document: Any, patch: list) -> Any:
    """Apply the RFC 6902 ``patch`` to a copy of ``document``.

    Args:
        document: Any JSON value; it is never mutated.
        patch: A list of operation objects, applied in order.

    Returns:
        The patched document, sharing no containers with the inputs.

    Raises:
        JsonPatchError: The patch is not a list, or an operation is malformed
            or cannot be applied.  The message names the 0-based operation.
        JsonPointerError: A pointer is malformed or does not resolve.
        JsonPatchTestFailed: A ``test`` operation does not match.
    """
    if not isinstance(patch, list):
        raise JsonPatchError(f"patch must be a list, got {type(patch).__name__}")
    result = _clone(document)
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise type(exc)(f"operation {index}: {exc}") from exc
    return result
