"""Apply RFC 6902 JSON Patch documents using RFC 6901 JSON Pointers.

:func:`apply_patch` works on a private copy of the target document and returns
that copy only when every operation succeeds.  Any failure raises and leaves the
caller's document and patch untouched, so application is atomic.

Errors
------
:class:`JsonPatchError`
    Base class (a ``ValueError``): malformed patches and failed operations.
:class:`JsonPointerError`
    A pointer is malformed or does not resolve, including invalid array indices
    and missing parents.
:class:`JsonPatchTestError`
    A ``test`` operation found a different value.

Removing the whole document (``remove`` with path ``""``) is rejected because no
document would remain.  Operation members that an operation does not use are
ignored, as RFC 6902 requires.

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

_BAD_ESCAPE = re.compile(r"~(?![01])")
_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or cannot be applied."""


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer is malformed or does not resolve."""


class JsonPatchTestError(JsonPatchError):
    """Raised when a ``test`` operation does not match."""


def parse_pointer(pointer: str) -> list[str]:
    """Split a JSON Pointer into its unescaped reference tokens.

    Args:
        pointer: ``""`` (the whole document) or a string starting with ``/``.

    Returns:
        The tokens, with ``~1`` decoded to ``/`` and then ``~0`` to ``~``.

    Raises:
        JsonPointerError: ``pointer`` is not a string, lacks the leading ``/``
            or contains a ``~`` not followed by ``0`` or ``1``.
    """
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if not pointer:
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    if _BAD_ESCAPE.search(pointer):
        raise JsonPointerError(f"invalid '~' escape in pointer: {pointer!r}")
    return [token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")]


def resolve_pointer(document: object, pointer: str) -> object:
    """Return a copy of the value that ``pointer`` references in ``document``.

    Raises:
        JsonPointerError: The pointer is malformed or does not resolve.
    """
    return _clone(_walk(document, parse_pointer(pointer)))


def apply_patch(document: object, patch: list) -> object:
    """Apply ``patch`` to a copy of ``document`` and return the result.

    Args:
        document: A JSON value (dicts, lists and scalars).  Never mutated.
        patch: A list of RFC 6902 operation dicts, applied in order.  Never
            mutated, and the result shares no containers with it.

    Returns:
        The patched document.

    Raises:
        JsonPatchError: ``patch`` is not a list or an operation is malformed or
            cannot be applied.
        JsonPointerError: A ``path`` or ``from`` pointer is malformed or does
            not resolve.
        JsonPatchTestError: A ``test`` operation does not match.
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


def _clone(value: object) -> object:
    """Deep-copy a JSON value, giving every container its own copy.

    Unlike :func:`copy.deepcopy`, containers referenced twice are not shared in
    the copy, so changing one location never changes another.
    """
    if isinstance(value, dict):
        return {key: _clone(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone(item) for item in value]
    return copy.deepcopy(value)


def _array_index(token: str, limit: int) -> int:
    """Return ``token`` as an array index in ``range(limit)``."""
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPointerError(f"invalid array index: {token!r}")
    # Compare lengths first so that huge digit strings are never converted.
    if len(token) > len(str(limit)) or int(token) >= limit:
        raise JsonPointerError(f"array index out of range: {token}")
    return int(token)


def _child_key(container: object, token: str) -> str | int:
    """Return the key or index of the existing child named by ``token``."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member not found: {token!r}")
        return token
    if isinstance(container, list):
        return _array_index(token, len(container))
    raise JsonPointerError(f"cannot look up {token!r} in a {type(container).__name__}")


def _walk(document: object, tokens: list[str]) -> object:
    """Return the value (not a copy) referenced by ``tokens``."""
    for token in tokens:
        document = document[_child_key(document, token)]
    return document


def _add(document: object, tokens: list[str], value: object) -> object:
    """Add ``value`` at ``tokens`` and return the (possibly new) document."""
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    elif isinstance(parent, list):
        # Adding may target one past the end, either by number or with "-".
        position = len(parent) if token == "-" else _array_index(token, len(parent) + 1)
        parent.insert(position, value)
    else:
        raise JsonPointerError(f"cannot add {token!r} to a {type(parent).__name__}")
    return document


def _remove(document: object, tokens: list[str]) -> object:
    """Remove the existing value at ``tokens`` and return it."""
    if not tokens:
        raise JsonPatchError("cannot remove the whole document")
    parent = _walk(document, tokens[:-1])
    return parent.pop(_child_key(parent, tokens[-1]))


def _replace(document: object, tokens: list[str], value: object) -> object:
    """Replace the existing value at ``tokens`` and return the document."""
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    parent[_child_key(parent, tokens[-1])] = value
    return document


def _json_equal(left: object, right: object) -> bool:
    """Compare two values by JSON type and value (``True`` is not ``1``)."""
    if isinstance(left, dict) or isinstance(right, dict):
        return (
            isinstance(left, dict)
            and isinstance(right, dict)
            and left.keys() == right.keys()
            and all(_json_equal(item, right[key]) for key, item in left.items())
        )
    if isinstance(left, list) or isinstance(right, list):
        return (
            isinstance(left, list)
            and isinstance(right, list)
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
    """Apply one operation to the private ``document`` and return the result."""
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
        if not _json_equal(_walk(document, path), expected):
            raise JsonPatchTestError(f"test failed at {operation['path']!r}")
        return document

    source = parse_pointer(_member(operation, "from"))
    if name == "copy":
        return _add(document, path, _clone(_walk(document, source)))
    if len(path) > len(source) and path[: len(source)] == source:
        raise JsonPatchError("cannot move a value into its own descendant")
    if path == source:
        _walk(document, source)  # A no-op, but the source must still exist.
        return document
    return _add(document, path, _remove(document, source))
