"""Apply RFC 6902 JSON Patch documents atomically.

Paths are RFC 6901 JSON Pointers.  A pointer is either ``""`` (the whole
document) or a sequence of ``/``-prefixed reference tokens in which ``~1``
stands for ``/`` and ``~0`` stands for ``~``; any other use of ``~`` is
invalid.  Array indices are ``0`` or ASCII digits without a leading zero.  The
token ``-`` (the position after the last element) is only meaningful as the
destination of ``add``, ``move`` and ``copy``.

:func:`apply_patch` works on a private copy of the document, so it is atomic:
either every operation succeeds and the patched copy is returned, or an error
is raised and nothing the caller holds has changed.

Every error raised for a bad patch or pointer is a :class:`JsonPatchError`.

Only the Python standard library is used; results are fully deterministic.
"""

import copy
import re
from collections.abc import Mapping

__all__ = [
    "JsonPatchError",
    "JsonPatchTestError",
    "JsonPointerError",
    "apply_patch",
    "parse_pointer",
    "resolve_pointer",
    "unescape_token",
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


def unescape_token(token: str) -> str:
    """Decode one RFC 6901 reference token.

    Raises:
        JsonPointerError: ``token`` has a ``~`` not followed by ``0`` or ``1``.
    """
    if _BAD_ESCAPE.search(token):
        raise JsonPointerError(f"invalid escape in token {token!r}")
    # ``~1`` must be decoded first so that ``~01`` becomes ``~1``, not ``/``.
    return token.replace("~1", "/").replace("~0", "~")


def parse_pointer(pointer: str) -> list[str]:
    """Split ``pointer`` into its unescaped reference tokens.

    Raises:
        JsonPointerError: ``pointer`` is not a string, is non-empty without a
            leading ``/``, or contains an invalid escape.
    """
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if not pointer:
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    return [unescape_token(token) for token in pointer[1:].split("/")]


def _array_index(array: list, token: str, *, for_add: bool = False) -> int:
    """Return the index ``token`` names in ``array``.

    With ``for_add`` the position just past the end (``len(array)`` or ``-``)
    is also accepted.
    """
    if token == "-":
        if for_add:
            return len(array)
        raise JsonPointerError("array index '-' does not refer to an existing element")
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r}")
    limit = len(array) if for_add else len(array) - 1
    # Compare lengths first: int() refuses extremely long digit strings.
    if len(token) > len(str(len(array))) or int(token) > limit:
        raise JsonPointerError(f"array index {token} is out of range")
    return int(token)


def _child_key(container: object, token: str) -> str | int:
    """Return the key or index of the existing child ``token`` names."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member {token!r} does not exist")
        return token
    if isinstance(container, list):
        return _array_index(container, token)
    raise JsonPointerError(f"cannot look up {token!r} in {type(container).__name__}")


def _walk(document: object, tokens: list[str]) -> object:
    for token in tokens:
        document = document[_child_key(document, token)]
    return document


def resolve_pointer(document: object, pointer: str) -> object:
    """Return the value ``pointer`` refers to inside ``document``.

    The document is not modified.  The result is the referenced object itself,
    not a copy.

    Raises:
        JsonPointerError: the pointer is malformed or does not resolve.
    """
    return _walk(document, parse_pointer(pointer))


def _clone(value: object) -> object:
    """Copy a JSON value so that no container is shared, even between aliases."""
    if isinstance(value, dict):
        return {key: _clone(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone(item) for item in value]
    return copy.deepcopy(value)


def _add(document: object, tokens: list[str], value: object) -> object:
    """Insert ``value`` at ``tokens`` and return the (possibly new) root."""
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(parent, token, for_add=True), value)
    else:
        raise JsonPointerError(f"cannot add {token!r} to {type(parent).__name__}")
    return document


def _remove(document: object, tokens: list[str]) -> object:
    """Delete the value at ``tokens`` from its parent and return it."""
    if not tokens:
        raise JsonPatchError("cannot remove the whole document")
    parent = _walk(document, tokens[:-1])
    return parent.pop(_child_key(parent, tokens[-1]))


def _replace(document: object, tokens: list[str], value: object) -> object:
    """Overwrite the existing value at ``tokens`` and return the root."""
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    parent[_child_key(parent, tokens[-1])] = value
    return document


def _json_equal(left: object, right: object) -> bool:
    """Compare by JSON type and value, so ``True`` differs from ``1``."""
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(item, right[key]) for key, item in left.items()
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    return type(left) is type(right) and left == right


def _member(operation: Mapping, name: str) -> object:
    if name not in operation:
        raise JsonPatchError(f"missing {name!r} member")
    return operation[name]


def _apply_operation(document: object, operation: object) -> object:
    """Apply one operation to ``document`` in place and return the root."""
    if not isinstance(operation, Mapping):
        raise JsonPatchError(f"operation must be an object, got {type(operation).__name__}")
    op = _member(operation, "op")
    if op not in _OPERATIONS:
        raise JsonPatchError(f"unknown op {op!r}")
    path = _member(operation, "path")
    tokens = parse_pointer(path)

    if op == "add":
        return _add(document, tokens, _clone(_member(operation, "value")))
    if op == "remove":
        _remove(document, tokens)
        return document
    if op == "replace":
        return _replace(document, tokens, _clone(_member(operation, "value")))
    if op == "test":
        expected = _member(operation, "value")
        if not _json_equal(_walk(document, tokens), expected):
            raise JsonPatchTestError(f"test failed at {path!r}")
        return document

    source = parse_pointer(_member(operation, "from"))
    if op == "copy":
        return _add(document, tokens, _clone(_walk(document, source)))
    if source == tokens:
        _walk(document, source)  # A no-op move still requires an existing source.
        return document
    if tokens[: len(source)] == source:
        raise JsonPatchError("cannot move a value into its own descendant")
    value = _remove(document, source)
    return _add(document, tokens, value)


def apply_patch(document: object, patch: list) -> object:
    """Apply the RFC 6902 ``patch`` to a copy of ``document``.

    Operations run in order, each seeing the result of the previous ones.
    Members an operation does not use are ignored.

    Args:
        document: Any JSON value built from dicts, lists and scalars.  It is
            never modified.
        patch: A list (or tuple) of operation objects.

    Returns:
        The patched document, sharing no containers with ``document`` or
        ``patch``.

    Raises:
        JsonPatchTestError: a ``test`` operation did not match.
        JsonPointerError: a pointer is malformed, an array index is invalid or
            a target or parent does not exist.
        JsonPatchError: the patch or an operation is otherwise invalid.  This
            is also the base class of the two errors above.
    """
    if not isinstance(patch, (list, tuple)):
        raise JsonPatchError(f"patch must be a list, got {type(patch).__name__}")
    result = _clone(document)
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise type(exc)(f"operation {index}: {exc}") from exc
    return result
