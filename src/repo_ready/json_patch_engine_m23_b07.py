"""Apply RFC 6902 JSON Patch documents atomically, using RFC 6901 pointers.

:func:`apply_patch` works on a private copy of the document and returns it only
when every operation succeeds.  Any failure raises and discards that copy, so
the caller's document and patch are never mutated and no partial result escapes.

Pointers
--------
A pointer is either ``""`` (the whole document) or a sequence of ``/``-prefixed
reference tokens.  ``~1`` decodes to ``/`` and ``~0`` to ``~``; any other use of
``~`` is an error.  An array index is ``0`` or a digit string without a leading
zero.  The token ``-`` (the position after the last element) is accepted only
as the destination of ``add``, ``move`` and ``copy``.

Operations
----------
``add``, ``remove``, ``replace``, ``move``, ``copy`` and ``test`` follow RFC
6902.  Members an operation does not use are ignored.  Removing the whole
document is an error because no JSON value would remain.  ``test`` compares
JSON values: ``1`` equals ``1.0``, but booleans never equal numbers.

Only the Python standard library is used; results are fully deterministic.
"""

import copy
import re

__all__ = [
    "JsonPatchError",
    "JsonPointerError",
    "PatchTestError",
    "apply_patch",
    "parse_pointer",
    "resolve_pointer",
    "unescape_token",
]

_OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")
_BAD_ESCAPE = re.compile(r"~(?![01])")
_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")


class JsonPatchError(ValueError):
    """A patch is malformed or one of its operations cannot be applied."""


class JsonPointerError(JsonPatchError):
    """A JSON Pointer is malformed or does not resolve in the document."""


class PatchTestError(JsonPatchError):
    """A ``test`` operation found a different value."""


def unescape_token(token: str) -> str:
    """Decode the ``~1`` and ``~0`` escapes of one reference token.

    Raises :class:`JsonPointerError` for any other use of ``~``.
    """
    if _BAD_ESCAPE.search(token):
        raise JsonPointerError(f"invalid escape in pointer token {token!r}")
    # "~1" must be decoded first so that "~01" yields "~1" rather than "/".
    return token.replace("~1", "/").replace("~0", "~")


def parse_pointer(pointer: str) -> list[str]:
    """Split ``pointer`` into unescaped reference tokens.

    Raises :class:`JsonPointerError` when ``pointer`` is not a string, is
    non-empty without a leading ``/``, or contains an invalid escape.
    """
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if not pointer:
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    return [unescape_token(token) for token in pointer[1:].split("/")]


def _clone(value: object) -> object:
    """Deep copy ``value`` so that no two containers in the result are shared."""
    if isinstance(value, dict):
        return {key: _clone(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone(item) for item in value]
    return copy.deepcopy(value)


def _index(token: str, length: int, *, insert: bool = False) -> int:
    """Return the array position named by ``token``.

    With ``insert`` the position may equal ``length`` and ``-`` is accepted.
    """
    if insert and token == "-":
        return length
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r}")
    limit = length if insert else length - 1
    # Compare digit counts first: int() refuses extremely long strings.
    if len(token) > len(str(length)) or int(token) > limit:
        raise JsonPointerError(f"array index {token} is out of range for length {length}")
    return int(token)


def _child_key(container: object, token: str) -> str | int:
    """Return the key or index of the existing child ``token`` of ``container``."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member {token!r} does not exist")
        return token
    if isinstance(container, list):
        return _index(token, len(container))
    raise JsonPointerError(f"cannot look up {token!r} in a {type(container).__name__}")


def _walk(document: object, tokens: list[str]) -> object:
    """Return the value (not a copy) found by following ``tokens``."""
    for token in tokens:
        document = document[_child_key(document, token)]
    return document


def resolve_pointer(document: object, pointer: str) -> object:
    """Return a copy of the value that ``pointer`` references in ``document``.

    Raises :class:`JsonPointerError` when the pointer is malformed or the value
    does not exist.
    """
    return _clone(_walk(document, parse_pointer(pointer)))


def _add(document: object, tokens: list[str], value: object) -> object:
    """Insert ``value`` at ``tokens`` and return the resulting document."""
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    elif isinstance(parent, list):
        parent.insert(_index(token, len(parent), insert=True), value)
    else:
        raise JsonPointerError(f"cannot add {token!r} to a {type(parent).__name__}")
    return document


def _remove(document: object, tokens: list[str]) -> object:
    """Delete the value at ``tokens`` from ``document`` and return that value."""
    if not tokens:
        raise JsonPatchError("cannot remove the whole document")
    parent = _walk(document, tokens[:-1])
    return parent.pop(_child_key(parent, tokens[-1]))


def _replace(document: object, tokens: list[str], value: object) -> object:
    """Overwrite the existing value at ``tokens`` and return the document."""
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    parent[_child_key(parent, tokens[-1])] = value
    return document


def _json_equal(left: object, right: object) -> bool:
    """Compare two values with the equality rules of RFC 6902 section 4.6."""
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
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    return left == right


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

    if name == "remove":
        _remove(document, tokens)
        return document
    if name in ("move", "copy"):
        source_pointer = _member(operation, "from")
        source = parse_pointer(source_pointer)
        value = _walk(document, source)
        if name == "copy":
            return _add(document, tokens, _clone(value))
        if source == tokens:
            return document
        if tokens[: len(source)] == source:
            raise JsonPatchError(
                f"cannot move {source_pointer!r} into its own descendant {path!r}"
            )
        return _add(document, tokens, _remove(document, source))

    value = _member(operation, "value")
    if name == "add":
        return _add(document, tokens, _clone(value))
    if name == "replace":
        return _replace(document, tokens, _clone(value))
    if not _json_equal(_walk(document, tokens), value):
        raise PatchTestError(f"test failed at {path!r}")
    return document


def apply_patch(document: object, patch: list) -> object:
    """Return a new document with every operation of ``patch`` applied in order.

    Args:
        document: Any JSON value (dicts, lists and scalars).  Not mutated.
        patch: A list of RFC 6902 operation dicts.  Not mutated.

    Returns:
        The patched copy of ``document``.

    Raises:
        JsonPointerError: A pointer is malformed, a parent or target is
            missing, or an array index is invalid.
        PatchTestError: A ``test`` operation failed.
        JsonPatchError: The patch or an operation is otherwise invalid.  This
            is the base class of the two errors above.

    Errors raised by an operation are prefixed with its 0-based position.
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
