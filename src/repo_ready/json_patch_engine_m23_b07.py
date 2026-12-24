"""Apply RFC 6902 JSON Patch documents using RFC 6901 JSON Pointers.

Documents are built from ``dict`` objects, ``list`` arrays and scalar values.
:func:`apply_patch` works on a private copy of the document and returns it only
when every operation succeeds, so a failing patch has no effect: the caller's
document and patch are never mutated.

Choices where the RFCs leave room:

* Array indices are ``0`` or ASCII digits without a leading zero.  ``-`` names
  the position after the last element and is valid only as the target of
  ``add``, ``move`` or ``copy``.
* The whole document (pointer ``""``) can be added or replaced, not removed.
* ``test`` compares by JSON type: ``true`` does not equal ``1``, while ``1``
  equals ``1.0``.
* Unrecognised members of an operation object are ignored.

Only the Python standard library is used; results are fully deterministic.
"""

import copy
import re
from collections.abc import Mapping
from typing import Any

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


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or cannot be applied.

    ``index`` is the 0-based position of the failing operation, or ``None``
    when the error is not tied to one.
    """

    index: int | None = None


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer is malformed or does not resolve."""


class JsonPatchTestError(JsonPatchError):
    """Raised when a ``test`` operation does not match."""


def unescape_token(token: str) -> str:
    """Decode one reference token (``~1`` to ``/``, then ``~0`` to ``~``).

    Raises :class:`JsonPointerError` when ``~`` is not followed by ``0`` or
    ``1``.
    """
    if _BAD_ESCAPE.search(token):
        raise JsonPointerError(f"invalid escape in reference token {token!r}")
    return token.replace("~1", "/").replace("~0", "~")


def parse_pointer(pointer: str) -> list[str]:
    """Split ``pointer`` into unescaped reference tokens.

    The empty string refers to the whole document and yields ``[]``.  Raises
    :class:`JsonPointerError` for a non-string, a non-empty pointer that does
    not start with ``/`` or an invalid escape.
    """
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if not pointer:
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    return [unescape_token(token) for token in pointer[1:].split("/")]


def _array_index(token: str, length: int, *, insert: bool = False) -> int:
    """Return ``token`` as an index into an array of ``length`` elements.

    With ``insert`` the position ``length`` (also written ``-``) is allowed.
    """
    if token == "-":
        if insert:
            return length
        raise JsonPointerError("array index '-' refers to a nonexistent element")
    if not _INDEX.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r}")
    limit = length if insert else length - 1
    # Compare digit counts first so that huge tokens are never converted.
    if len(token) > len(str(length)) or int(token) > limit:
        raise JsonPointerError(f"array index {token} is out of range for length {length}")
    return int(token)


def _child_key(container: Any, token: str) -> str | int:
    """Return the key or index of the existing child named by ``token``."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member {token!r} does not exist")
        return token
    if isinstance(container, list):
        return _array_index(token, len(container))
    raise JsonPointerError(f"cannot look up {token!r} in a {type(container).__name__}")


def _walk(document: Any, tokens: list[str]) -> Any:
    for token in tokens:
        document = document[_child_key(document, token)]
    return document


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value that ``pointer`` references inside ``document``.

    The value itself is returned, not a copy; ``document`` is not modified.
    Raises :class:`JsonPointerError` when the pointer is malformed or does not
    resolve.
    """
    return _walk(document, parse_pointer(pointer))


def _clone(value: Any) -> Any:
    """Deep-copy ``value``, giving repeated containers independent copies."""
    if isinstance(value, dict):
        return {key: _clone(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone(item) for item in value]
    return copy.deepcopy(value)


def _add(document: Any, tokens: list[str], value: Any) -> Any:
    """Add ``value`` at ``tokens`` and return the (possibly new) document."""
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(token, len(parent), insert=True), value)
    else:
        raise JsonPointerError(f"cannot add {token!r} to a {type(parent).__name__}")
    return document


def _remove(document: Any, tokens: list[str]) -> Any:
    """Remove and return the value at ``tokens``."""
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


def _json_equal(left: Any, right: Any) -> bool:
    """Compare two values as RFC 6902 section 4.6 requires."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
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
    return left == right


def _member(operation: Mapping, name: str) -> Any:
    if name not in operation:
        raise JsonPatchError(f"operation is missing {name!r}")
    return operation[name]


def _apply_operation(document: Any, operation: Any) -> Any:
    """Apply one operation to ``document`` and return the resulting document."""
    if not isinstance(operation, Mapping):
        raise JsonPatchError(f"operation must be an object, got {type(operation).__name__}")
    name = _member(operation, "op")
    if name not in ("add", "remove", "replace", "move", "copy", "test"):
        raise JsonPatchError(f"unknown operation {name!r}")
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
    value = _walk(document, source)
    if name == "copy":
        return _add(document, path, _clone(value))
    if source == path:
        return document
    if path[: len(source)] == source:
        raise JsonPatchError("cannot move a value into its own descendant")
    _remove(document, source)
    return _add(document, path, value)


def apply_patch(document: Any, patch: list) -> Any:
    """Return a copy of ``document`` with every operation in ``patch`` applied.

    Args:
        document: The JSON value to patch; it is never mutated.
        patch: A list of RFC 6902 operation objects, applied in order.

    Returns:
        The patched document, sharing no containers with the arguments.

    Raises:
        JsonPointerError: A pointer is malformed or does not resolve, including
            invalid array indices and missing parents.
        JsonPatchTestError: A ``test`` operation does not match.
        JsonPatchError: Any other invalid patch or operation.  It is the base
            class of the two errors above.

    Any error aborts the whole patch, so no partial result is ever visible.
    """
    if not isinstance(patch, list):
        raise JsonPatchError(f"patch must be a list, got {type(patch).__name__}")
    result = _clone(document)
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            exc.index = index
            raise
    return result
