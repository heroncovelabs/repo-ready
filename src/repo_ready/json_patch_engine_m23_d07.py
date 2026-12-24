"""Apply RFC 6902 JSON Patch documents atomically.

Locations are RFC 6901 JSON Pointers.  A patch is applied to a private copy of
the document, which is returned only when every operation succeeds.  The
caller's document and patch are never mutated, so a failure part way through a
patch leaves nothing to undo.

Rules worth knowing:

* Array indices are ``0`` or ASCII digits without a leading zero.  ``-`` names
  the position after the last element and is only usable as an ``add``,
  ``move`` or ``copy`` destination.
* ``add`` and ``replace`` at the pointer ``""`` replace the whole document;
  removing the whole document is an error.
* ``test`` compares by JSON type: ``true`` is not ``1``, while ``1`` equals
  ``1.0``.
* Operation members that an operation does not use are ignored.

Only the Python standard library is used; results are fully deterministic.
"""

import copy
import re

__all__ = [
    "JsonPatchError",
    "JsonPatchTestFailed",
    "JsonPointerError",
    "apply_patch",
    "parse_pointer",
    "resolve_pointer",
    "unescape_token",
]

_OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")
_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_BAD_ESCAPE = re.compile(r"~(?![01])")


class JsonPatchError(ValueError):
    """A patch is malformed or one of its operations cannot be applied."""


class JsonPointerError(JsonPatchError):
    """A JSON Pointer is malformed or does not address a usable location."""


class JsonPatchTestFailed(JsonPatchError):
    """A ``test`` operation found a value other than the expected one."""


def unescape_token(token: str) -> str:
    """Decode one reference token: ``~1`` becomes ``/`` and ``~0`` becomes ``~``.

    Raises:
        JsonPointerError: If ``~`` is not followed by ``0`` or ``1``.
    """
    if _BAD_ESCAPE.search(token):
        raise JsonPointerError(f"invalid escape in token {token!r}")
    # ~1 must be decoded first so that "~01" yields "~1" rather than "/".
    return token.replace("~1", "/").replace("~0", "~")


def parse_pointer(pointer: str) -> list[str]:
    """Split a JSON Pointer into unescaped reference tokens.

    The empty pointer addresses the whole document and yields ``[]``.

    Raises:
        JsonPointerError: If ``pointer`` is not a string, is non-empty without
            a leading ``/`` or contains an invalid escape.
    """
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if not pointer:
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    return [unescape_token(token) for token in pointer[1:].split("/")]


def _array_index(token: str, length: int, *, for_insert: bool = False) -> int:
    """Return the list index named by ``token`` for a list of ``length`` items.

    With ``for_insert`` the position one past the end is allowed, spelled
    either as that number or as ``-``.
    """
    if token == "-":
        if for_insert:
            return length
        raise JsonPointerError("array index '-' does not refer to an existing element")
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r}")
    limit = length if for_insert else length - 1
    # Comparing digit counts first avoids converting arbitrarily long strings.
    if len(token) > len(str(length)) or int(token) > limit:
        raise JsonPointerError(f"array index {token} is out of range for length {length}")
    return int(token)


def _child_key(container, token: str):
    """Return the key or index of the existing child ``token`` of ``container``."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member {token!r} does not exist")
        return token
    if isinstance(container, list):
        return _array_index(token, len(container))
    raise JsonPointerError(
        f"cannot look up {token!r} in a {type(container).__name__} value"
    )


def _walk(document, tokens: list[str]):
    """Return the value addressed by ``tokens`` without copying it."""
    for token in tokens:
        document = document[_child_key(document, token)]
    return document


def resolve_pointer(document, pointer: str):
    """Return a copy of the value that ``pointer`` addresses in ``document``.

    Raises:
        JsonPointerError: If the pointer is malformed or the location does not
            exist.
    """
    return _clone(_walk(document, parse_pointer(pointer)))


def _clone(value):
    """Deep-copy ``value``, giving every occurrence of a container its own copy.

    Unlike a plain :func:`copy.deepcopy`, containers that the input shares
    between two locations do not stay shared, so editing one location cannot
    change the other.
    """
    if isinstance(value, dict):
        return {key: _clone(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone(item) for item in value]
    return copy.deepcopy(value)


def _equal(actual, expected) -> bool:
    """Compare two values using the RFC 6902 ``test`` rules."""
    if isinstance(actual, bool) or isinstance(expected, bool):
        return actual is expected
    if isinstance(actual, dict) or isinstance(expected, dict):
        return (
            isinstance(actual, dict)
            and isinstance(expected, dict)
            and actual.keys() == expected.keys()
            and all(_equal(actual[key], expected[key]) for key in actual)
        )
    if isinstance(actual, list) or isinstance(expected, list):
        return (
            isinstance(actual, list)
            and isinstance(expected, list)
            and len(actual) == len(expected)
            and all(map(_equal, actual, expected))
        )
    return actual == expected


def _add(document, tokens: list[str], value):
    """Add ``value`` at ``tokens`` and return the resulting document."""
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(token, len(parent), for_insert=True), value)
    else:
        raise JsonPointerError(f"cannot add {token!r} to a {type(parent).__name__} value")
    return document


def _remove(document, tokens: list[str]):
    """Remove the value at ``tokens`` in place and return it."""
    if not tokens:
        raise JsonPointerError("cannot remove the whole document")
    parent = _walk(document, tokens[:-1])
    return parent.pop(_child_key(parent, tokens[-1]))


def _replace(document, tokens: list[str], value):
    """Replace the existing value at ``tokens`` and return the document."""
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    parent[_child_key(parent, tokens[-1])] = value
    return document


def _member(operation: dict, name: str):
    if name not in operation:
        raise JsonPatchError(f"missing required member {name!r}")
    return operation[name]


def _apply_operation(document, operation):
    """Apply one operation to ``document`` and return the resulting document."""
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation must be an object, got {type(operation).__name__}")
    name = _member(operation, "op")
    if name not in _OPERATIONS:
        raise JsonPatchError(f"unknown op {name!r}")
    path = _member(operation, "path")
    tokens = parse_pointer(path)

    if name == "remove":
        _remove(document, tokens)
        return document
    if name in ("add", "replace"):
        value = _clone(_member(operation, "value"))
        apply = _add if name == "add" else _replace
        return apply(document, tokens, value)
    if name == "test":
        expected = _member(operation, "value")
        if not _equal(_walk(document, tokens), expected):
            raise JsonPatchTestFailed(f"test failed at {path!r}")
        return document

    source = parse_pointer(_member(operation, "from"))
    if name == "copy":
        return _add(document, tokens, _clone(_walk(document, source)))
    if len(source) < len(tokens) and tokens[: len(source)] == source:
        raise JsonPointerError("cannot move a location into its own descendant")
    value = _walk(document, source)
    if source == tokens:
        return document
    _remove(document, source)
    return _add(document, tokens, value)


def apply_patch(document, patch: list):
    """Return a new document with every operation of ``patch`` applied in order.

    Args:
        document: Any JSON value.  It is not mutated.
        patch: A list of RFC 6902 operation dicts.  It is not mutated.

    Returns:
        The patched copy of ``document``.

    Raises:
        JsonPatchError: If ``patch`` is not a list or an operation is
            malformed.  The message of an operation failure starts with
            ``operation N:``, where ``N`` is its 0-based position.
        JsonPointerError: If a pointer is malformed or an operation addresses
            an invalid or missing location.
        JsonPatchTestFailed: If a ``test`` operation does not match.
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
