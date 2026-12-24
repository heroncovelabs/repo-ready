"""Apply RFC 6902 JSON Patch documents using RFC 6901 JSON Pointers.

Documents are plain JSON-like values: dicts, lists and scalars.  Neither the
target document nor the patch is ever mutated.  :func:`apply_patch` works on a
private copy and returns it only when every operation succeeds, so a failing
patch is rolled back as a whole and the caller sees only an exception.

Operations
----------
``add``
    Set an object member (replacing any existing one), insert into an array
    before the given index (``-`` or the array length appends), or replace the
    whole document when ``path`` is ``""``.
``remove``
    Delete an existing member or element.  The document root cannot be removed.
``replace``
    Overwrite an existing member, element or the whole document.
``move``
    Remove the value at ``from`` and add it at ``path``.  ``from`` must not be a
    proper prefix of ``path``.  Equal pointers leave the document unchanged.
``copy``
    Add an independent copy of the value at ``from`` at ``path``.
``test``
    Require the value at ``path`` to equal ``value`` under JSON equality:
    numbers compare numerically, and booleans never equal numbers.

Array indices are ``0`` or ASCII digits without a leading zero.  Operation
members that an operation does not use are ignored.

Only the Python standard library is used; results are fully deterministic.
"""

import re
from collections.abc import Mapping
from numbers import Number

__all__ = [
    "JsonPatchError",
    "JsonPatchTestError",
    "JsonPointerError",
    "apply_patch",
    "parse_pointer",
    "resolve_pointer",
    "unescape_token",
]

_INDEX = re.compile(r"0|[1-9][0-9]*")
_BAD_ESCAPE = re.compile(r"~(?![01])")
_OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")


class JsonPointerError(ValueError):
    """A JSON Pointer is malformed or does not resolve in the document."""


class JsonPatchError(ValueError):
    """A patch is malformed or one of its operations cannot be applied."""


class JsonPatchTestError(JsonPatchError):
    """A ``test`` operation found a value different from the expected one."""


def unescape_token(token: str) -> str:
    """Decode one reference token, turning ``~1`` into ``/`` and ``~0`` into ``~``.

    Raises:
        TypeError: ``token`` is not a string.
        JsonPointerError: ``token`` has a ``~`` not followed by ``0`` or ``1``.
    """
    if not isinstance(token, str):
        raise TypeError(f"token must be a str, got {type(token).__name__}")
    if _BAD_ESCAPE.search(token):
        raise JsonPointerError(f"invalid escape in token {token!r}")
    # "~1" goes first so that "~01" decodes to "~1" and not to "/".
    return token.replace("~1", "/").replace("~0", "~")


def parse_pointer(pointer: str) -> list[str]:
    """Split ``pointer`` into unescaped tokens; ``""`` (the root) gives ``[]``.

    Raises:
        TypeError: ``pointer`` is not a string.
        JsonPointerError: ``pointer`` is non-empty without a leading ``/`` or
            contains an invalid escape.
    """
    if not isinstance(pointer, str):
        raise TypeError(f"pointer must be a str, got {type(pointer).__name__}")
    if not pointer:
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    return [unescape_token(token) for token in pointer[1:].split("/")]


def _array_index(token: str, length: int, *, insert: bool = False) -> int:
    """Return the list index named by ``token`` in an array of ``length`` items.

    With ``insert`` true, ``-`` and ``length`` itself are also accepted.
    """
    if insert and token == "-":
        return length
    if not _INDEX.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r}")
    limit = length if insert else length - 1
    # Compare digit counts first: int() refuses extremely long digit strings.
    if len(token) > len(str(length)) or int(token) > limit:
        raise JsonPointerError(f"array index {token} is out of range for length {length}")
    return int(token)


def _child(container: object, token: str) -> object:
    """Return the existing member or element of ``container`` named ``token``."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member {token!r} does not exist")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(token, len(container))]
    raise JsonPointerError(f"cannot look up {token!r} in {type(container).__name__}")


def _walk(document: object, tokens: list[str]) -> object:
    for token in tokens:
        document = _child(document, token)
    return document


def resolve_pointer(document: object, pointer: str) -> object:
    """Return the value that ``pointer`` refers to in ``document``.

    The value is returned as is, not copied; ``document`` is not modified.

    Raises:
        TypeError: ``pointer`` is not a string.
        JsonPointerError: ``pointer`` is malformed, names a missing member,
            uses an invalid or out-of-range array index (including ``-``) or
            descends into a scalar.
    """
    return _walk(document, parse_pointer(pointer))


def _clone(value: object) -> object:
    """Copy every dict and list in ``value``.

    Unlike :func:`copy.deepcopy`, containers that are shared in the input become
    independent, so patching one location never changes another.
    """
    if isinstance(value, dict):
        return {key: _clone(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone(item) for item in value]
    return value


def _equal(left: object, right: object) -> bool:
    """Compare two values with the equality rules of RFC 6902 section 4.6."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict):
        return (
            isinstance(right, dict)
            and left.keys() == right.keys()
            and all(_equal(item, right[key]) for key, item in left.items())
        )
    if isinstance(left, list):
        return (
            isinstance(right, list)
            and len(left) == len(right)
            and all(map(_equal, left, right))
        )
    if isinstance(left, Number):
        return isinstance(right, Number) and left == right
    return type(left) is type(right) and left == right


def _add(document: object, tokens: list[str], value: object) -> object:
    """Add ``value`` at ``tokens`` and return the resulting document."""
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(token, len(parent), insert=True), value)
    else:
        raise JsonPointerError(f"cannot add {token!r} to {type(parent).__name__}")
    return document


def _remove(document: object, tokens: list[str]) -> object:
    """Remove the value at ``tokens`` in place and return it."""
    if not tokens:
        raise JsonPointerError("cannot remove the document root")
    parent = _walk(document, tokens[:-1])
    token = tokens[-1]
    value = _child(parent, token)
    if isinstance(parent, dict):
        del parent[token]
    else:
        del parent[_array_index(token, len(parent))]
    return value


def _replace(document: object, tokens: list[str], value: object) -> object:
    """Overwrite the existing value at ``tokens`` and return the document."""
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    token = tokens[-1]
    _child(parent, token)
    if isinstance(parent, dict):
        parent[token] = value
    else:
        parent[_array_index(token, len(parent))] = value
    return document


def _member(operation: Mapping, name: str) -> object:
    if name not in operation:
        raise JsonPatchError(f"missing member {name!r}")
    return operation[name]


def _pointer_member(operation: Mapping, name: str) -> list[str]:
    pointer = _member(operation, name)
    if not isinstance(pointer, str):
        raise JsonPatchError(f"member {name!r} must be a str, got {type(pointer).__name__}")
    return parse_pointer(pointer)


def _apply_operation(document: object, operation: object) -> object:
    """Apply one operation to the private ``document`` and return the result."""
    if not isinstance(operation, Mapping):
        raise JsonPatchError(f"operation must be an object, got {type(operation).__name__}")
    name = _member(operation, "op")
    if name not in _OPERATIONS:
        raise JsonPatchError(f"unknown op {name!r}")
    path = _pointer_member(operation, "path")

    if name == "add":
        return _add(document, path, _clone(_member(operation, "value")))
    if name == "remove":
        _remove(document, path)
        return document
    if name == "replace":
        return _replace(document, path, _clone(_member(operation, "value")))
    if name == "test":
        expected = _member(operation, "value")
        if not _equal(_walk(document, path), expected):
            raise JsonPatchTestError(f"test failed at {operation['path']!r}")
        return document

    source = _pointer_member(operation, "from")
    if name == "copy":
        return _add(document, path, _clone(_walk(document, source)))
    if len(source) < len(path) and path[: len(source)] == source:
        raise JsonPatchError("cannot move a value into its own descendant")
    if source == path:
        _walk(document, source)
        return document
    return _add(document, path, _remove(document, source))


def apply_patch(document: object, patch: list | tuple) -> object:
    """Apply ``patch`` to a copy of ``document`` and return the patched copy.

    Args:
        document: JSON-like value to patch; it is never modified.
        patch: List (or tuple) of operation objects, applied in order.  It is
            never modified, and the result shares no dict or list with it.

    Returns:
        The patched document.  An empty patch returns an equal copy.

    Raises:
        JsonPatchTestError: A ``test`` operation did not match.
        JsonPatchError: ``patch`` is not a list or tuple, or an operation is
            malformed or cannot be applied.  Messages for operation failures
            start with ``operation <index>:``; pointer failures keep the
            :class:`JsonPointerError` as ``__cause__``.
    """
    if not isinstance(patch, (list, tuple)):
        raise JsonPatchError(f"patch must be a list, got {type(patch).__name__}")
    result = _clone(document)
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPointerError as exc:
            raise JsonPatchError(f"operation {index}: {exc}") from exc
        except JsonPatchError as exc:
            raise type(exc)(f"operation {index}: {exc}") from exc
    return result
