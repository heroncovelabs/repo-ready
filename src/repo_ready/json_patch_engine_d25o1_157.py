"""Apply RFC 6902 JSON Patch documents using RFC 6901 JSON Pointers.

Documents are Python values as produced by :func:`json.loads`: dicts, lists
and scalars.  :func:`apply_patch` works on a private copy of the document, so
it is atomic: either every operation succeeds and the patched copy is
returned, or an error is raised.  Neither the document nor the patch passed by
the caller is ever mutated, and the result shares no container with them.

Rules
-----
* A pointer is ``""`` (the whole document) or starts with ``/``.  ``~1``
  decodes to ``/`` and ``~0`` to ``~``; any other use of ``~`` is rejected.
* An array index is ``0`` or ASCII digits without a leading zero.  ``-``
  names the position after the last element and is only usable as the target
  of ``add`` (including the destination of ``move`` and ``copy``).
* The parent of a target location must already exist.
* The whole document can be added, replaced, moved, copied or tested, but not
  removed.
* ``move`` must not move a location into one of its own descendants.  Moving
  a location onto itself leaves the document unchanged.
* ``test`` compares JSON values: ``1`` equals ``1.0``, but ``true`` does not
  equal ``1``.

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
]

_INDEX = re.compile(r"0|[1-9][0-9]*")
_BAD_ESCAPE = re.compile(r"~(?![01])")
_OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or cannot be applied."""


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer is invalid or does not resolve."""


class JsonPatchTestError(JsonPatchError):
    """Raised when a ``test`` operation finds a different value."""


def parse_pointer(pointer: str) -> list[str]:
    """Split ``pointer`` into its unescaped reference tokens.

    Raises :class:`JsonPointerError` when ``pointer`` is not a string, is
    non-empty without a leading ``/``, or contains an invalid ``~`` escape.
    """
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a str, got {type(pointer).__name__}")
    if not pointer:
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    if _BAD_ESCAPE.search(pointer):
        raise JsonPointerError(f"invalid '~' escape in pointer: {pointer!r}")
    # "~1" is decoded first so that "~01" yields "~1" rather than "/".
    return [token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")]


def _array_index(token: str, length: int, *, inserting: bool = False) -> int:
    """Return the list index named by ``token`` for a list of ``length``.

    With ``inserting``, ``-`` and ``length`` itself are valid positions.
    """
    if token == "-":
        if inserting:
            return length
        raise JsonPointerError("array index '-' refers to a nonexistent element")
    if not _INDEX.fullmatch(token):
        raise JsonPointerError(f"invalid array index: {token!r}")
    limit = length if inserting else length - 1
    # Compare digit counts first: int() refuses extremely long strings.
    if len(token) > len(str(length)) or int(token) > limit:
        raise JsonPointerError(f"array index out of range: {token}")
    return int(token)


def _child(node: object, token: str) -> object:
    """Return the existing member or element ``token`` of ``node``."""
    if isinstance(node, dict):
        if token not in node:
            raise JsonPointerError(f"missing object member: {token!r}")
        return node[token]
    if isinstance(node, list):
        return node[_array_index(token, len(node))]
    raise JsonPointerError(f"cannot look up {token!r} in a {type(node).__name__}")


def _walk(document: object, tokens: list[str]) -> object:
    for token in tokens:
        document = _child(document, token)
    return document


def resolve_pointer(document: object, pointer: str) -> object:
    """Return the value at ``pointer`` in ``document`` without modifying it.

    The returned value is the one inside ``document``, not a copy.  Raises
    :class:`JsonPointerError` when the pointer is invalid or does not resolve.
    """
    return _walk(document, parse_pointer(pointer))


def _clone(value: object) -> object:
    """Deep-copy ``value``; repeated references become independent copies."""
    if isinstance(value, dict):
        return {key: _clone(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone(item) for item in value]
    return copy.deepcopy(value)


def _equal(left: object, right: object) -> bool:
    """Compare two values with JSON type semantics."""
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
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
    return left == right


def _add(document: object, tokens: list[str], value: object) -> object:
    """Add ``value`` at ``tokens`` and return the resulting document."""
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


def _remove(document: object, tokens: list[str]) -> object:
    """Remove the value at ``tokens`` in place and return it."""
    if not tokens:
        raise JsonPatchError("cannot remove the whole document")
    parent = _walk(document, tokens[:-1])
    token = tokens[-1]
    value = _child(parent, token)
    if isinstance(parent, dict):
        del parent[token]
    else:
        del parent[_array_index(token, len(parent))]
    return value


def _replace(document: object, tokens: list[str], value: object) -> object:
    """Replace the existing value at ``tokens`` and return the document."""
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


def _member(operation: dict, name: str) -> object:
    if name not in operation:
        raise JsonPatchError(f"missing {name!r} member")
    return operation[name]


def _apply_operation(document: object, operation: object) -> object:
    """Apply one operation to ``document`` and return the resulting document."""
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation must be a dict, got {type(operation).__name__}")
    name = _member(operation, "op")
    if name not in _OPERATIONS:
        raise JsonPatchError(f"unknown op: {name!r}")
    path = parse_pointer(_member(operation, "path"))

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

    source = parse_pointer(_member(operation, "from"))
    if name == "copy":
        return _add(document, path, _clone(_walk(document, source)))
    if len(path) > len(source) and path[: len(source)] == source:
        raise JsonPatchError("cannot move a location into its own descendant")
    if path == source:
        _walk(document, source)
        return document
    value = _remove(document, source)
    return _add(document, path, value)


def apply_patch(document: object, patch: list) -> object:
    """Return a copy of ``document`` with every operation in ``patch`` applied.

    Args:
        document: JSON value to patch.  It is never mutated.
        patch: List of operation dicts, applied in order.  Members that an
            operation does not define are ignored.

    Returns:
        The patched document.

    Raises:
        JsonPatchError: The patch is not a list, or an operation is malformed
            or cannot be applied.  The message names the zero-based index of
            the failing operation.
        JsonPointerError: A pointer is invalid or does not resolve (subclass
            of :class:`JsonPatchError`).
        JsonPatchTestError: A ``test`` operation failed (subclass of
            :class:`JsonPatchError`).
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
