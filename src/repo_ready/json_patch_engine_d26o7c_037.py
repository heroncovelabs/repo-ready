"""Apply RFC 6902 JSON Patch documents atomically, using RFC 6901 pointers.

A JSON document is made of ``dict`` objects, ``list`` arrays and scalars.
:func:`apply_patch` works on a private copy of the document and returns it
only when every operation succeeds, so a failing patch has no effect: neither
the document nor the patch passed by the caller is ever mutated.

Pointers
--------
A pointer is either ``""`` (the whole document) or a sequence of
``/``-prefixed reference tokens.  Inside a token ``~1`` stands for ``/`` and
``~0`` for ``~``; any other use of ``~`` is invalid.  Array indices are ``0``
or ASCII digits without a leading zero.  The token ``-`` (the position after
the last element) is only meaningful as the target of an insertion.

Operations
----------
``add``, ``remove``, ``replace``, ``move``, ``copy`` and ``test`` behave as in
RFC 6902.  Members an operation does not use are ignored.  Removing the whole
document is rejected because no JSON document would remain.  ``test`` compares
JSON values: booleans never equal numbers, while ``1`` equals ``1.0``.

Only the Python standard library is used; results are fully deterministic.
"""

import copy
import re

__all__ = [
    "JsonPatchError",
    "JsonPatchTestError",
    "JsonPointerError",
    "apply_patch",
    "parse_pointer",
    "resolve_pointer",
    "unescape_token",
]

_OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")
_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_BAD_ESCAPE = re.compile(r"~(?![01])")


class JsonPointerError(ValueError):
    """A JSON Pointer is malformed or does not resolve in the document."""


class JsonPatchError(ValueError):
    """A JSON Patch is malformed or one of its operations cannot be applied."""


class JsonPatchTestError(JsonPatchError):
    """A ``test`` operation found a value different from the expected one."""


def unescape_token(token: str) -> str:
    """Decode one reference token, turning ``~1`` into ``/`` and ``~0`` into ``~``.

    Raises :class:`JsonPointerError` for a ``~`` not followed by ``0`` or ``1``.
    """
    if _BAD_ESCAPE.search(token):
        raise JsonPointerError(f"invalid escape in token {token!r}")
    # ``~1`` must be decoded first so that ``~01`` yields ``~1``, not ``/``.
    return token.replace("~1", "/").replace("~0", "~")


def parse_pointer(pointer: str) -> list[str]:
    """Split ``pointer`` into its unescaped reference tokens.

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


def _array_index(token: str, length: int, *, insert: bool = False) -> int:
    """Return the list index named by ``token`` for an array of ``length`` items.

    With ``insert`` the position ``length`` (also spelled ``-``) is allowed.
    """
    if token == "-":
        if insert:
            return length
        raise JsonPointerError("'-' refers to a nonexistent array element")
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r}")
    limit = length if insert else length - 1
    # Comparing digit counts first avoids converting arbitrarily long integers.
    if len(token) > len(str(length)) or int(token) > limit:
        raise JsonPointerError(f"array index {token} is out of range for length {length}")
    return int(token)


def _child_key(node: object, token: str) -> str | int:
    """Return the key or index of the existing child of ``node`` named ``token``."""
    if isinstance(node, dict):
        if token not in node:
            raise JsonPointerError(f"member {token!r} does not exist")
        return token
    if isinstance(node, list):
        return _array_index(token, len(node))
    raise JsonPointerError(f"cannot look up {token!r} in a {type(node).__name__} value")


def _walk(document: object, tokens: list[str]) -> object:
    node = document
    for token in tokens:
        node = node[_child_key(node, token)]
    return node


def resolve_pointer(document: object, pointer: str) -> object:
    """Return the value that ``pointer`` references in ``document``.

    The document is not modified; the result is the referenced object itself,
    not a copy.  Raises :class:`JsonPointerError` when the pointer is malformed
    or does not resolve.
    """
    return _walk(document, parse_pointer(pointer))


def _clone(value: object) -> object:
    """Deep-copy ``value`` as a tree, so that no two containers stay aliased."""
    if isinstance(value, dict):
        return {key: _clone(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone(item) for item in value]
    return copy.deepcopy(value)


def _json_equal(left: object, right: object) -> bool:
    """Compare two values with the equality rules of RFC 6902 section 4.6."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, dict):
        return (
            isinstance(right, dict)
            and left.keys() == right.keys()
            and all(_json_equal(item, right[key]) for key, item in left.items())
        )
    if isinstance(left, list):
        return (
            isinstance(right, list)
            and len(left) == len(right)
            and all(map(_json_equal, left, right))
        )
    return left == right


def _add(document: object, tokens: list[str], value: object) -> object:
    """Insert ``value`` at ``tokens`` and return the resulting document."""
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(token, len(parent), insert=True), value)
    else:
        raise JsonPointerError(f"cannot add {token!r} to a {type(parent).__name__} value")
    return document


def _remove(document: object, tokens: list[str]) -> object:
    """Delete the value at ``tokens`` in place and return it."""
    if not tokens:
        raise JsonPatchError("cannot remove the whole document")
    parent = _walk(document, tokens[:-1])
    return parent.pop(_child_key(parent, tokens[-1]))


def _member(operation: dict, name: str) -> object:
    if name not in operation:
        raise JsonPatchError(f"missing {name!r} member")
    return operation[name]


def _apply_operation(document: object, operation: object) -> object:
    """Apply one operation to ``document`` and return the resulting document."""
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation must be an object, got {type(operation).__name__}")
    name = _member(operation, "op")
    if name not in _OPERATIONS:
        raise JsonPatchError(f"unknown op {name!r}")
    path = _member(operation, "path")
    tokens = parse_pointer(path)

    if name == "add":
        return _add(document, tokens, _clone(_member(operation, "value")))
    if name == "remove":
        _remove(document, tokens)
        return document
    if name == "replace":
        value = _clone(_member(operation, "value"))
        if not tokens:
            return value
        parent = _walk(document, tokens[:-1])
        parent_key = _child_key(parent, tokens[-1])
        parent[parent_key] = value
        return document
    if name == "test":
        expected = _member(operation, "value")
        if not _json_equal(_walk(document, tokens), expected):
            raise JsonPatchTestError(f"test failed at {path!r}")
        return document

    source = parse_pointer(_member(operation, "from"))
    if name == "copy":
        return _add(document, tokens, _clone(_walk(document, source)))
    if len(source) < len(tokens) and tokens[: len(source)] == source:
        raise JsonPatchError("cannot move a value into one of its own descendants")
    if source == tokens:
        _walk(document, source)
        return document
    return _add(document, tokens, _remove(document, source))


def apply_patch(document: object, patch: list) -> object:
    """Return a new document with the RFC 6902 ``patch`` applied to ``document``.

    Args:
        document: The JSON value to patch.  It is never mutated.
        patch: A list of operation dicts, applied in order.  It is never
            mutated, and the result shares no containers with it.

    Returns:
        The patched copy of ``document``.

    Raises:
        JsonPatchTestError: A ``test`` operation did not match.
        JsonPatchError: ``patch`` is not a list, or an operation is malformed
            or cannot be applied (including invalid pointers and indices).
            The message names the 0-based position of the failing operation.
            No partial result is exposed.
    """
    if not isinstance(patch, list):
        raise JsonPatchError(f"patch must be an array, got {type(patch).__name__}")
    result = _clone(document)
    for position, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchTestError as exc:
            raise JsonPatchTestError(f"operation {position}: {exc}") from exc
        except (JsonPatchError, JsonPointerError) as exc:
            raise JsonPatchError(f"operation {position}: {exc}") from exc
    return result
