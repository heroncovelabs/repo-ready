"""Apply RFC 6902 JSON Patch documents using RFC 6901 JSON Pointers.

A patch is applied to a private copy of the document, so it is atomic: either
every operation succeeds and the patched copy is returned, or an error is
raised and nothing changes.  Neither the document nor the patch is mutated, and
the result shares no dict or list with either of them.

Every failure raises :class:`JsonPatchError` or one of its subclasses:
:class:`JsonPointerError` for pointers that are malformed or cannot be
followed, and :class:`JsonPatchTestError` for a ``test`` operation whose value
differs.

Choices where the RFCs leave room:

* Removing the whole document (``remove`` with path ``""``) is an error.
* Moving a location onto itself leaves the document unchanged, provided the
  location exists.
* Operation members that an operation does not use are ignored.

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
]

_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_BAD_ESCAPE = re.compile(r"~(?![01])")


class JsonPatchError(ValueError):
    """Raised when a patch is invalid or cannot be applied."""


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer is malformed or cannot be followed."""


class JsonPatchTestError(JsonPatchError):
    """Raised when a ``test`` operation does not match."""


def parse_pointer(pointer: str) -> list[str]:
    """Split ``pointer`` into its unescaped reference tokens.

    ``""`` addresses the whole document and yields ``[]``.  Raises
    :class:`JsonPointerError` when ``pointer`` is not a string, is non-empty
    without a leading ``/``, or has a ``~`` not followed by ``0`` or ``1``.
    """
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if not pointer:
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    if _BAD_ESCAPE.search(pointer):
        raise JsonPointerError(f"invalid '~' escape in pointer: {pointer!r}")
    # "~1" must be decoded before "~0" so that "~01" becomes "~1", not "/".
    return [token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")]


def _array_index(token: str, length: int, *, allow_end: bool = False) -> int:
    """Return the list index named by ``token`` for a list of ``length`` items.

    With ``allow_end`` (insertion), ``-`` and ``length`` are also accepted.
    """
    if allow_end and token == "-":
        return length
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPointerError(f"invalid array index: {token!r}")
    limit = length if allow_end else length - 1
    # Comparing digit counts first avoids converting arbitrarily long tokens.
    if len(token) > len(str(length)) or int(token) > limit:
        raise JsonPointerError(f"array index out of range: {token}")
    return int(token)


def _child_key(container: object, token: str) -> str | int:
    """Return the key or index of the existing child ``token`` of ``container``."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member not found: {token!r}")
        return token
    if isinstance(container, list):
        return _array_index(token, len(container))
    raise JsonPointerError(f"cannot look up {token!r} in a {type(container).__name__}")


def _walk(document: object, tokens: list[str]) -> object:
    """Return the value reached by following ``tokens`` from ``document``."""
    for token in tokens:
        document = document[_child_key(document, token)]
    return document


def resolve_pointer(document: object, pointer: str) -> object:
    """Return the value that ``pointer`` addresses in ``document``.

    The value is returned as is (not copied) and ``document`` is not modified.
    Raises :class:`JsonPointerError` when the pointer is malformed or does not
    address an existing value.
    """
    return _walk(document, parse_pointer(pointer))


def _clone(value: object) -> object:
    """Deep-copy a JSON value, giving every occurrence its own containers."""
    if isinstance(value, dict):
        return {key: _clone(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone(item) for item in value]
    return copy.deepcopy(value)


def _json_equal(left: object, right: object) -> bool:
    """Compare two values by JSON type and value (RFC 6902 section 4.6)."""
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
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
    """Insert ``value`` at ``tokens`` and return the (possibly new) root."""
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(token, len(parent), allow_end=True), value)
    else:
        raise JsonPointerError(f"cannot add {token!r} to a {type(parent).__name__}")
    return document


def _remove(document: object, tokens: list[str]) -> object:
    """Delete the value at ``tokens`` in place and return it."""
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


def _member(operation: Mapping, name: str) -> object:
    if name not in operation:
        raise JsonPatchError(f"missing {name!r} member")
    return operation[name]


def _apply_operation(document: object, operation: object) -> object:
    """Apply one operation to ``document`` and return the resulting root."""
    if not isinstance(operation, Mapping):
        raise JsonPatchError(f"operation must be an object, got {type(operation).__name__}")
    op = _member(operation, "op")
    if op not in ("add", "remove", "replace", "move", "copy", "test"):
        raise JsonPatchError(f"unknown op: {op!r}")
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
    if len(source) < len(tokens) and tokens[: len(source)] == source:
        raise JsonPatchError("cannot move a location into its own descendant")
    if source == tokens:
        _walk(document, source)
        return document
    value = _remove(document, source)
    return _add(document, tokens, value)


def apply_patch(document: object, patch: list) -> object:
    """Return a copy of ``document`` with every operation in ``patch`` applied.

    Args:
        document: Any JSON value (dict, list, string, number, bool or None).
        patch: A list (or tuple) of RFC 6902 operation objects, applied in
            order.

    Returns:
        The patched document.  The arguments are never modified.

    Raises:
        JsonPatchError: ``patch`` or an operation is invalid or cannot be
            applied.  Messages name the zero-based index of the failed
            operation.
        JsonPointerError: A pointer is malformed or cannot be followed.
        JsonPatchTestError: A ``test`` operation does not match.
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
