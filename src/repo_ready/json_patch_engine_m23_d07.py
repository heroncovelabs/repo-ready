"""Apply RFC 6902 JSON Patch documents using RFC 6901 JSON Pointers.

:func:`apply_patch` works on a private copy of the document and returns it only
when every operation has succeeded.  A failing operation raises, the copy is
discarded and the caller's document and patch are left untouched, so a patch is
applied either completely or not at all.

Pointers
--------
A pointer is either ``""`` (the whole document) or a sequence of reference
tokens, each introduced by ``/``.  Inside a token ``~1`` stands for ``/`` and
``~0`` for ``~``; any other use of ``~`` is invalid.  Only dicts and lists can
be traversed.  A list index is ``0`` or ASCII digits without a leading zero.
The token ``-`` names the position after the last element and is only valid as
the destination of ``add``, ``move`` or ``copy``.

Operations
----------
``add``, ``remove``, ``replace``, ``move``, ``copy`` and ``test`` behave as
described in RFC 6902.  Unrecognised members of an operation are ignored.
Removing the whole document is rejected because no document would remain, and
``move`` rejects a ``from`` location that is a proper prefix of ``path``.
``test`` compares JSON values: booleans never equal numbers, while numbers are
compared numerically (``1`` equals ``1.0``).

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

_BAD_ESCAPE = re.compile(r"~(?![01])")
_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or cannot be applied."""


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer is malformed or does not resolve."""


class JsonPatchTestFailed(JsonPatchError):
    """Raised when a ``test`` operation finds a different value."""


def unescape_token(token: str) -> str:
    """Decode the ``~1`` and ``~0`` escapes of one reference token.

    Raises :class:`JsonPointerError` when ``~`` is not followed by ``0`` or
    ``1``.
    """
    if _BAD_ESCAPE.search(token):
        raise JsonPointerError(f"invalid escape in pointer token {token!r}")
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


def resolve_pointer(document: object, pointer: str) -> object:
    """Return a copy of the value that ``pointer`` names in ``document``.

    Raises :class:`JsonPointerError` when the pointer is malformed or the
    location does not exist.
    """
    return _clone(_lookup(document, parse_pointer(pointer)))


def apply_patch(document: object, patch: list) -> object:
    """Return the result of applying ``patch`` to a copy of ``document``.

    Args:
        document: Any JSON value; it is never mutated.
        patch: List of operation dicts, applied in order; it is never mutated.

    Returns:
        The patched document, sharing no dict or list with the arguments.

    Raises:
        JsonPointerError: A pointer is malformed or does not resolve, an array
            index is invalid or a parent is missing.
        JsonPatchTestFailed: A ``test`` operation did not match.
        JsonPatchError: The patch or an operation is otherwise invalid.  Both
            exceptions above are subclasses of this one.
    """
    if not isinstance(patch, list):
        raise JsonPatchError(f"patch must be a list, got {type(patch).__name__}")
    result = _clone(document)
    for number, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise type(exc)(f"operation {number}: {exc}") from exc
    return result


def _clone(value: object) -> object:
    """Deep copy ``value`` so that no container is shared, even with itself."""
    if isinstance(value, dict):
        return {key: _clone(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone(item) for item in value]
    return copy.deepcopy(value)


def _array_index(token: str, limit: int) -> int:
    """Return ``token`` as a list index in ``range(limit)``."""
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r}")
    # Comparing lengths first avoids converting arbitrarily long digit strings.
    if len(token) > len(str(limit)) or int(token) >= limit:
        raise JsonPointerError(f"array index {token} is out of range")
    return int(token)


def _child_key(container: object, token: str) -> str | int:
    """Return the key or index of the existing child named by ``token``."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member {token!r} does not exist")
        return token
    if isinstance(container, list):
        return _array_index(token, len(container))
    raise JsonPointerError(f"cannot look up {token!r} in {type(container).__name__}")


def _lookup(document: object, tokens: list[str]) -> object:
    """Return the value (not a copy) found by following ``tokens``."""
    value = document
    for token in tokens:
        value = value[_child_key(value, token)]
    return value


def _add(document: object, tokens: list[str], value: object) -> object:
    """Insert ``value`` at ``tokens`` and return the resulting document."""
    if not tokens:
        return value
    parent = _lookup(document, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    elif isinstance(parent, list):
        index = len(parent) if token == "-" else _array_index(token, len(parent) + 1)
        parent.insert(index, value)
    else:
        raise JsonPointerError(f"cannot add {token!r} to {type(parent).__name__}")
    return document


def _remove(document: object, tokens: list[str]) -> object:
    """Delete the value at ``tokens`` and return it."""
    if not tokens:
        raise JsonPatchError("cannot remove the whole document")
    parent = _lookup(document, tokens[:-1])
    return parent.pop(_child_key(parent, tokens[-1]))


def _replace(document: object, tokens: list[str], value: object) -> object:
    """Overwrite the existing value at ``tokens`` and return the document."""
    if not tokens:
        return value
    parent = _lookup(document, tokens[:-1])
    parent[_child_key(parent, tokens[-1])] = value
    return document


def _equal(left: object, right: object) -> bool:
    """Compare two values with the JSON equality rules of RFC 6902."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_equal, left, right))
    return left == right


def _member(operation: dict, name: str) -> object:
    """Return a required member of ``operation``."""
    if name not in operation:
        raise JsonPatchError(f"missing {name!r} member")
    return operation[name]


def _apply_operation(document: object, operation: object) -> object:
    """Apply one operation to ``document`` in place and return the new root."""
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation must be a dict, got {type(operation).__name__}")
    op = _member(operation, "op")
    if op not in ("add", "remove", "replace", "move", "copy", "test"):
        raise JsonPatchError(f"unknown op {op!r}")
    path = parse_pointer(_member(operation, "path"))

    if op == "add":
        return _add(document, path, _clone(_member(operation, "value")))
    if op == "remove":
        _remove(document, path)
        return document
    if op == "replace":
        return _replace(document, path, _clone(_member(operation, "value")))
    if op == "test":
        expected = _member(operation, "value")
        if not _equal(_lookup(document, path), expected):
            raise JsonPatchTestFailed(f"test failed at {operation['path']!r}")
        return document

    source = parse_pointer(_member(operation, "from"))
    value = _lookup(document, source)
    if op == "copy":
        return _add(document, path, _clone(value))
    if source == path:
        return document
    if path[: len(source)] == source:
        raise JsonPatchError("cannot move a location into its own descendant")
    _remove(document, source)
    return _add(document, path, value)
