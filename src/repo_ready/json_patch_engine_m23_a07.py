"""Apply RFC 6902 JSON Patch documents atomically, using RFC 6901 pointers.

:func:`apply_patch` works on a private copy of the document and returns that
copy only when every operation succeeds.  On any failure an exception is
raised and the partially patched copy is discarded, so the caller's document
and patch are never mutated.

Pointers
--------
A JSON Pointer is either ``""`` (the whole document) or a sequence of
``/``-prefixed reference tokens.  Within a token ``~1`` stands for ``/`` and
``~0`` for ``~``; any other use of ``~`` is invalid.  An array index is ``0``
or ASCII digits without a leading zero.  The token ``-`` names the position
after the last element and is only valid as the target of an insertion.

Operations
----------
``add``, ``remove``, ``replace``, ``move``, ``copy`` and ``test`` follow RFC
6902.  Members an operation does not use are ignored.  Removing the whole
document is an error because no JSON document would remain, and a location
cannot be moved into one of its own descendants.  ``test`` compares by JSON
type: ``1`` equals ``1.0`` but ``true`` does not equal ``1``.

Only the Python standard library is used; results are fully deterministic.
"""

import copy
import re

__all__ = [
    "JSONPatchError",
    "JSONPatchTestError",
    "JSONPointerError",
    "apply_patch",
    "parse_pointer",
    "resolve_pointer",
    "unescape_token",
]

_BAD_ESCAPE = re.compile(r"~(?![01])")
_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")


class JSONPatchError(ValueError):
    """Raised when a patch is malformed or cannot be applied."""


class JSONPointerError(JSONPatchError):
    """Raised when a JSON Pointer is invalid or does not resolve."""


class JSONPatchTestError(JSONPatchError):
    """Raised when a ``test`` operation does not match."""


def unescape_token(token: str) -> str:
    """Decode one RFC 6901 reference token.

    Raises :class:`JSONPointerError` when ``~`` is not followed by ``0`` or
    ``1``.
    """
    if _BAD_ESCAPE.search(token):
        raise JSONPointerError(f"invalid escape in pointer token {token!r}")
    # "~1" must be decoded first so that "~01" yields "~1" rather than "/".
    return token.replace("~1", "/").replace("~0", "~")


def parse_pointer(pointer: str) -> list[str]:
    """Split ``pointer`` into its decoded reference tokens.

    Raises :class:`JSONPointerError` when ``pointer`` is not a string, is
    non-empty without a leading ``/`` or contains an invalid escape.
    """
    if not isinstance(pointer, str):
        raise JSONPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if not pointer:
        return []
    if not pointer.startswith("/"):
        raise JSONPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    return [unescape_token(token) for token in pointer[1:].split("/")]


def _array_index(token: str, length: int, *, insert: bool = False) -> int:
    """Return the list position named by ``token``.

    With ``insert`` the position one past the end (also written ``-``) is
    allowed.
    """
    if insert and token == "-":
        return length
    if not _ARRAY_INDEX.fullmatch(token):
        raise JSONPointerError(f"invalid array index {token!r}")
    limit = length if insert else length - 1
    # Compare digit counts first: int() refuses extremely long strings.
    if len(token) > len(str(length)) or int(token) > limit:
        raise JSONPointerError(f"array index {token} is out of range for length {length}")
    return int(token)


def _child_key(container: object, token: str) -> str | int:
    """Return the key or index of the existing child ``token`` of ``container``."""
    if isinstance(container, dict):
        if token not in container:
            raise JSONPointerError(f"member {token!r} does not exist")
        return token
    if isinstance(container, list):
        return _array_index(token, len(container))
    raise JSONPointerError(f"cannot look up {token!r} in {type(container).__name__}")


def _walk(document: object, tokens: list[str]) -> object:
    """Return the value reached by following ``tokens`` from ``document``."""
    for token in tokens:
        document = document[_child_key(document, token)]
    return document


def resolve_pointer(document: object, pointer: str) -> object:
    """Return the value ``pointer`` refers to inside ``document``.

    The document is not modified and the value is returned as is, not copied.
    Raises :class:`JSONPointerError` when the pointer is invalid or does not
    resolve.
    """
    return _walk(document, parse_pointer(pointer))


def _clone(value: object) -> object:
    """Deep-copy ``value`` so that no two containers in the result are shared."""
    if isinstance(value, dict):
        return {key: _clone(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone(item) for item in value]
    return copy.deepcopy(value)


def _json_equal(left: object, right: object) -> bool:
    """Compare two values by the equality rules of RFC 6902 section 4.6."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)):
        return isinstance(right, (int, float)) and left == right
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
    return type(left) is type(right) and left == right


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
        raise JSONPointerError(f"cannot add {token!r} to {type(parent).__name__}")
    return document


def _remove(document: object, tokens: list[str]) -> object:
    """Delete the value at ``tokens`` and return it."""
    if not tokens:
        raise JSONPatchError("cannot remove the whole document")
    parent = _walk(document, tokens[:-1])
    return parent.pop(_child_key(parent, tokens[-1]))


def _replace(document: object, tokens: list[str], value: object) -> object:
    """Overwrite the existing value at ``tokens`` and return the document."""
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    parent[_child_key(parent, tokens[-1])] = value
    return document


def _member(operation: dict, name: str) -> object:
    if name not in operation:
        raise JSONPatchError(f"missing {name!r} member")
    return operation[name]


def _apply_operation(document: object, operation: object) -> object:
    """Apply one operation to ``document`` and return the resulting document."""
    if not isinstance(operation, dict):
        raise JSONPatchError(f"operation must be an object, got {type(operation).__name__}")
    name = _member(operation, "op")
    if name not in _OPERATIONS:
        raise JSONPatchError(f"unknown op {name!r}")
    pointer = _member(operation, "path")
    tokens = parse_pointer(pointer)

    if name == "add":
        return _add(document, tokens, _clone(_member(operation, "value")))
    if name == "remove":
        _remove(document, tokens)
        return document
    if name == "replace":
        return _replace(document, tokens, _clone(_member(operation, "value")))
    if name == "test":
        expected = _member(operation, "value")
        if not _json_equal(_walk(document, tokens), expected):
            raise JSONPatchTestError(f"test failed at {pointer!r}")
        return document

    source = parse_pointer(_member(operation, "from"))
    if name == "copy":
        return _add(document, tokens, _clone(_walk(document, source)))

    if len(source) < len(tokens) and tokens[: len(source)] == source:
        raise JSONPatchError("cannot move a location into its own descendant")
    if source == tokens:
        _walk(document, source)  # A no-op move still requires the location.
        return document
    value = _remove(document, source)
    return _add(document, tokens, value)


def apply_patch(document: object, patch: list) -> object:
    """Apply the RFC 6902 ``patch`` to ``document`` atomically.

    Args:
        document: A JSON value (dicts, lists and scalars).  It is not mutated.
        patch: A list of operation dicts, applied in order.  It is not mutated.

    Returns:
        A new patched document that shares no containers with the inputs.

    Raises:
        JSONPatchError: The patch or an operation is malformed or not allowed.
        JSONPointerError: A pointer is invalid or does not resolve, including
            a missing parent or a bad array index.
        JSONPatchTestError: A ``test`` operation did not match.

    Errors raised by an operation start with its 0-based position, for example
    ``operation 2:``.
    """
    if not isinstance(patch, list):
        raise JSONPatchError(f"patch must be a list, got {type(patch).__name__}")
    result = _clone(document)
    for position, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JSONPatchError as exc:
            raise type(exc)(f"operation {position}: {exc}") from exc
    return result
